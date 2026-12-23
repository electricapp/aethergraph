// Known answers for a feature row's stamp, held by both definitions of it:
// `stamp_matches_the_known_answers` in feature_table.rs reads these lines, and
// host_exec.cpp includes them against common.cuh.
//
// STAMP_KAT(version, dim, first, stamp): a row whose lane i is `first + i`.
STAMP_KAT(2ull, 1, 1.0f, 0x5bc1e3d7c0b52b2eull)
STAMP_KAT(2ull, 2, 1.0f, 0x15daba0386cfabe6ull)
STAMP_KAT(4ull, 3, -2.5f, 0x4eb84413110991c8ull)
STAMP_KAT(6ull, 4, 0.0f, 0xe554c32217c4056cull)
STAMP_KAT(2ull, 5, 100.0f, 0xab472fad5713e19dull)
STAMP_KAT(8ull, 64, 0.5f, 0x7ff12dfe629eeb7bull)
STAMP_KAT(2ull, 128, 1.0f, 0x147a698ec8532954ull)
STAMP_KAT(4ull, 130, -7.0f, 0xb49c217962b99472ull)
STAMP_KAT(2ull, 200, 3.0f, 0xd6661c98ff491af2ull)
STAMP_KAT(1099511627776ull, 384, 1000.0f, 0x65b3a5aad3c4f237ull)
STAMP_KAT(2ull, 602, 0.25f, 0x5b31bf18a13cdf73ull)
STAMP_KAT(10ull, 768, -1.0f, 0xb68b18ce369750c4ull)
