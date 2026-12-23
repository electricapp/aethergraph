use aethergraph_core::{NodeId, Seeds};
use numpy::{
    Element, PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use std::fmt;

/// Custom error type for AetherGraph Python bindings
#[derive(Debug)]
pub struct AetherGraphError(pub anyhow::Error);

impl fmt::Display for AetherGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl std::error::Error for AetherGraphError {}

impl From<anyhow::Error> for AetherGraphError {
    fn from(err: anyhow::Error) -> Self {
        Self(err)
    }
}

impl From<AetherGraphError> for PyErr {
    fn from(err: AetherGraphError) -> Self {
        PyException::new_err(format!("{}", err.0))
    }
}

// Define custom Python exception types
pyo3::create_exception!(
    aethergraph,
    GraphLoadError,
    PyException,
    "Error loading graph from file"
);
pyo3::create_exception!(
    aethergraph,
    SamplingError,
    PyException,
    "Error during graph sampling"
);
pyo3::create_exception!(
    aethergraph,
    CacheError,
    PyException,
    "Error accessing feature cache"
);
pyo3::create_exception!(
    aethergraph,
    ArrowConversionError,
    PyException,
    "Error converting to Arrow format"
);

/// Helper function to convert anyhow errors to specific Python exceptions
pub fn graph_load_error(msg: impl Into<String>) -> PyErr {
    GraphLoadError::new_err(msg.into())
}

pub fn sampling_error(msg: impl Into<String>) -> PyErr {
    SamplingError::new_err(msg.into())
}

pub fn cache_error(msg: impl Into<String>) -> PyErr {
    CacheError::new_err(msg.into())
}

pub fn arrow_conversion_error(msg: impl Into<String>) -> PyErr {
    ArrowConversionError::new_err(msg.into())
}

/// Convenience macro for converting anyhow errors to PyErr
#[macro_export]
macro_rules! py_err {
    ($err:expr) => {
        $err.map_err(|e| PyErr::new::<pyo3::exceptions::PyException, _>(format!("{:?}", e)))
    };
}

/// Copy a NumPy 1-d array of any stride into an owned `Vec`.
///
/// Callers that release the GIL / detach under `gil_used = false` must not
/// borrow the ndarray buffer across the detach — another free-threaded
/// Python thread can resize or free it. Own the bytes first; the copy is the
/// price of soundness on the free-threaded build (and is cheap relative to
/// the O(E)/gather work that follows).
pub fn copy_array1<T>(arr: PyReadonlyArray1<'_, T>) -> PyResult<Vec<T>>
where
    T: Copy + Element,
{
    if let Ok(values) = arr.as_slice() {
        return Ok(values.to_vec());
    }
    // Strided or misaligned; numpy's copy is neither.
    let packed = arr.call_method0("copy")?.cast_into::<PyArray1<T>>()?;
    let packed = packed.try_readonly()?;
    Ok(packed.as_slice()?.to_vec())
}

/// Node IDs parsed at the FFI edge, owned so they survive `py.detach`.
///
/// Takes a 1-D integer array of any width and stride, or whatever
/// `numpy.asarray` makes one of (a list, a CPU tensor). Every ID fits u32.
/// Floats are refused rather than truncated, and bools because a mask is not
/// a list of IDs.
pub struct NodeIds(Vec<NodeId>);

impl NodeIds {
    pub fn into_vec(self) -> Vec<NodeId> {
        self.0
    }
}

/// Why an argument is not a [`NodeIds`]. `ValueError` unless the caller has
/// its own exception for bad IDs.
#[derive(Debug)]
pub enum NodeIdError {
    OutOfRange(i128),
    NotIntegers(String),
    NotOneDimensional(usize),
    Python(PyErr),
}

impl fmt::Display for NodeIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(id) => write!(f, "node id {id} out of u32 range [0, {}]", u32::MAX),
            Self::NotIntegers(dtype) => write!(f, "node ids must be integers, got dtype {dtype}"),
            Self::NotOneDimensional(ndim) => {
                write!(f, "node ids must be one-dimensional, got {ndim} dimensions")
            }
            Self::Python(e) => write!(f, "{e}"),
        }
    }
}

impl From<PyErr> for NodeIdError {
    fn from(e: PyErr) -> Self {
        Self::Python(e)
    }
}

impl From<NodeIdError> for PyErr {
    fn from(e: NodeIdError) -> Self {
        match e {
            NodeIdError::Python(e) => e,
            other => PyValueError::new_err(other.to_string()),
        }
    }
}

impl<'py> FromPyObject<'_, 'py> for NodeIds {
    type Error = NodeIdError;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, NodeIdError> {
        let array = match obj.cast::<PyUntypedArray>() {
            Ok(array) => array.to_owned(),
            Err(_) => obj
                .py()
                .import("numpy")?
                .call_method1("asarray", (obj,))?
                .cast_into::<PyUntypedArray>()
                .map_err(PyErr::from)?,
        };
        if array.ndim() != 1 {
            return Err(NodeIdError::NotOneDimensional(array.ndim()));
        }
        if array.len() == 0 {
            // An empty list has no integers to give the array its dtype.
            return Ok(Self(Vec::new()));
        }
        macro_rules! any_width {
            ($($int:ty),*) => {
                $(if let Ok(ids) = array.cast::<PyArray1<$int>>() {
                    return own_ids(ids);
                })*
            };
        }
        any_width!(u32, i64, i32, u64, i16, u16, i8, u8);
        Err(NodeIdError::NotIntegers(array.dtype().to_string()))
    }
}

fn own_ids<T>(array: &Bound<'_, PyArray1<T>>) -> Result<NodeIds, NodeIdError>
where
    T: Element + Copy + Into<i128>,
    NodeId: TryFrom<T>,
{
    if let Ok(ids) = array.readonly().as_slice() {
        return narrow_ids(ids);
    }
    // Strided or misaligned; numpy's copy is neither.
    let packed = array
        .call_method0("copy")?
        .cast_into::<PyArray1<T>>()
        .map_err(PyErr::from)?;
    let packed = packed.readonly();
    narrow_ids(packed.as_slice().map_err(PyErr::from)?)
}

/// One pass with an exact allocation; the offending ID is looked up only on
/// failure, so the loop has no early exit.
fn narrow_ids<T>(ids: &[T]) -> Result<NodeIds, NodeIdError>
where
    T: Copy + Into<i128>,
    NodeId: TryFrom<T>,
{
    let mut in_range = true;
    let narrowed = ids
        .iter()
        .map(|&id| {
            let id = NodeId::try_from(id);
            in_range &= id.is_ok();
            id.unwrap_or_default()
        })
        .collect();
    if !in_range && let Some(&bad) = ids.iter().find(|&&id| NodeId::try_from(id).is_err()) {
        return Err(NodeIdError::OutOfRange(bad.into()));
    }
    Ok(NodeIds(narrowed))
}

/// Parse seeds (see [`NodeIds`]) and check every ID against `num_nodes` — the
/// graph's node count, or the seed node type's.
///
/// The returned [`Seeds`] is the proof the samplers take; an out-of-range ID
/// raises [`SamplingError`] here instead of panicking the sampler's
/// node-indexed tables.
pub fn extract_seed_batch(seeds: &Bound<'_, PyAny>, num_nodes: usize) -> PyResult<Seeds> {
    let ids = seeds.extract::<NodeIds>().map_err(|e| match e {
        NodeIdError::OutOfRange(_) => sampling_error(e.to_string()),
        other => other.into(),
    })?;
    Seeds::new(ids.into_vec(), num_nodes).map_err(|e| sampling_error(e.to_string()))
}
