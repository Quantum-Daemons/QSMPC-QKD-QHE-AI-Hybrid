"""What cryptography this repository's code calls, as data (Round 86).

`scripts/generate_cbom.py` turns this into a CycloneDX 1.7 document, `web/public/cbom/qsh.cdx.json`, which the Validations page renders. It is hand-written and
checked rather than scanned: each entry names files that must still contain the call, and `tests/test_r86_cbom.py` fails on any cryptographic import that no entry
accounts for. A scanner was not used because the one built for this job, CBOMkit's sonar-cryptography, carries SonarSource's source-available licence.

It covers the primitives this repository's own code selects or calls. It does not describe the internals of the libraries that implement them, and it says nothing about
whether any of this is validated: nothing here is FIPS 140-3 validated.

`nist_quantum_level` is the NIST security category of the entry, 0 where a cryptographically relevant quantum computer breaks it, and None where this project does not rate it.
`depends_on` names the entries an entry's own code combines, as the CBOM's dependency graph shows them: only the hybrid combiner has any. What the libraries
use inside (ML-KEM's SHA-3, for one) is not listed, so an entry with no `depends_on` has unknown dependencies, not none.
"""

from __future__ import annotations

from dataclasses import dataclass

BROWSER = "browser"
FULL = "full deployment"


@dataclass(frozen=True)
class CryptoAsset:
    ref: str
    name: str
    primitive: str                  # CycloneDX algorithmProperties.primitive
    family: str | None              # CycloneDX algorithm family registry, where it has one
    functions: tuple[str, ...]      # CycloneDX cryptoFunctions
    role: str
    standard: str
    scope: tuple[str, ...]
    evidence: tuple[tuple[str, str], ...]        # (file, text it must contain)
    parameter_set: str | None = None
    nist_quantum_level: int | None = None
    classical_bits: int | None = None
    mode: str | None = None
    curve: str | None = None
    oid: str | None = None
    depends_on: tuple[str, ...] = ()


BOTH = (BROWSER, FULL)

ASSETS: tuple[CryptoAsset, ...] = (
    CryptoAsset("ml-kem-768", "ML-KEM-768", "kem", "ML-KEM", ("keygen", "encapsulate", "decapsulate"),
                "The post-quantum half of the session key, by default; the MCP channel; the post-quantum half "
                "of the federation's pairwise mask seeds since Round 86, batch 46", "FIPS 203", BOTH,
                (("web/src/lib/clientCompute.ts", "ml_kem768"), ("src/qsh/pqc/hybrid_kem.py", 'DEFAULT_KEM = "ML-KEM-768"'),
                 ("web/src/lib/clientQFL.ts", "ml_kem768"), ("src/qsh/ai/federated.py", 'SECAGG_KEM = "ML-KEM-768"')),
                parameter_set="768", nist_quantum_level=3, oid="2.16.840.1.101.3.4.4.2"),
    CryptoAsset("ml-kem-1024", "ML-KEM-1024", "kem", "ML-KEM", ("keygen", "encapsulate", "decapsulate"),
                "The post-quantum half of the session key, when selected", "FIPS 203", BOTH,
                (("web/src/lib/clientCompute.ts", "ml_kem1024"),), parameter_set="1024", nist_quantum_level=5, oid="2.16.840.1.101.3.4.4.3"),
    CryptoAsset("x25519", "X25519", "key-agree", "ECDH", ("keygen", "keyderive"),
                "The classical half of the session key; federated mask seeds; the WireGuard handshake test", "RFC 7748", BOTH,
                (("web/src/lib/clientCompute.ts", '"@noble/curves/ed25519.js"'), ("web/src/lib/clientQFL.ts", "x25519"), ("src/qsh/pqc/hybrid_kem.py", "X25519PrivateKey")),
                nist_quantum_level=0, classical_bits=128, curve="other/Curve25519", oid="1.3.101.110"),
    CryptoAsset("ecdh-p256", "ECDH P-256", "key-agree", "ECDH", ("keygen", "keyderive"),
                "The IKEv2 key schedule test on the Validations page", "NIST SP 800-56A", (BROWSER,),
                (("web/src/lib/netkeys/ikev2.ts", '"@noble/curves/nist.js"'),), nist_quantum_level=0, classical_bits=128, curve="nist/P-256"),
    CryptoAsset("hkdf-sha256", "HKDF-SHA256", "kdf", "HKDF", ("keyderive",),
                "Session key derivation; federated mask seeds; the MCP channel", "RFC 5869", BOTH,
                (("web/src/lib/hybridCombiner.ts", "@noble/hashes/hkdf.js"), ("src/qsh/pqc/hybrid_kem.py", "HKDF(")),
                parameter_set="SHA-256", oid="1.2.840.113549.1.9.16.3.29"),
    CryptoAsset("hybrid-combiner", "ML-KEM + X25519 two-step HKDF combiner", "combiner", None, ("keyderive",),
                "Combines the two shared secrets with the transcript", "In the form of NIST SP 800-227 section 4.6.2; not validated", BOTH,
                (("web/src/lib/hybridCombiner.ts", "qsh/hybrid-kem/v2"), ("src/qsh/pqc/hybrid_kem.py", "qsh/hybrid-kem/v2")),
                depends_on=("ml-kem-768", "ml-kem-1024", "x25519", "hkdf-sha256")),
    CryptoAsset("aes-256-gcm", "AES-256-GCM", "ae", "AES", ("encrypt", "decrypt", "tag"),
                "Seals the PSI's messages, the MCP channel and the full deployment's records", "NIST SP 800-38D", BOTH,
                (("web/src/lib/clientMcp.ts", '"AES-GCM"'), ("src/qsh/pqc/transport.py", "AESGCM(")),
                parameter_set="256", nist_quantum_level=5, classical_bits=256, mode="gcm", oid="2.16.840.1.101.3.4.1.46"),
    CryptoAsset("chacha20-poly1305", "ChaCha20-Poly1305", "ae", "ChaCha20", ("encrypt", "decrypt", "tag"),
                "The WireGuard handshake test on the Validations page", "RFC 8439", (BROWSER,),
                (("web/src/lib/netkeys/noiseIKpsk2.ts", "chacha20poly1305"),), classical_bits=256,
                oid="1.2.840.113549.1.9.16.3.18"),     # id-alg-AEADChaCha20Poly1305, the CMS identifier (RFC 8103 section 3)
    CryptoAsset("ml-dsa-44", "ML-DSA-44", "signature", "ML-DSA", ("keygen", "sign", "verify"),
                "The C2PA tool's COSE layer: RFC 9964's ML-DSA-44 example, and a COSE_Sign1 signed with ML-DSA-44, which C2PA 2.5 allows (the tool signs with ML-DSA-65)",
                "FIPS 204; RFC 9964", (BROWSER,),
                (("web/src/lib/c2pa/cose.ts", "ml_dsa44"),), parameter_set="44", nist_quantum_level=2, oid="2.16.840.1.101.3.4.3.17"),
    CryptoAsset("ml-dsa-65", "ML-DSA-65", "signature", "ML-DSA", ("keygen", "sign", "verify"),
                "Signs each run's result, by default; the MCP channel; the C2PA tool's claim signatures and its one-time signer certificates", "FIPS 204", BOTH,
                (("web/src/lib/clientCompute.ts", "ml_dsa65"), ("src/qsh/pqc/signatures.py", "oqs.Signature")),
                parameter_set="65", nist_quantum_level=3, oid="2.16.840.1.101.3.4.3.18"),
    CryptoAsset("ml-dsa-87", "ML-DSA-87", "signature", "ML-DSA", ("keygen", "sign", "verify"),
                "Signs each run's result, when selected", "FIPS 204", BOTH,
                (("web/src/lib/clientCompute.ts", "ml_dsa87"),), parameter_set="87", nist_quantum_level=5, oid="2.16.840.1.101.3.4.3.19"),
    CryptoAsset("sha-256", "SHA-256", "hash", "SHA-2", ("digest",),
                "Inside HKDF and HMAC; digests of published files, including the check of every model file fetched from the Hub against its recorded digest and WebLLM's check of each model library against its recorded SRI digest; the account hashes of the PSI among banks; the C2PA tool's hashed URIs, data hashes and certificate key identifiers", "FIPS 180-4", BOTH,
                (("web/src/lib/clientMultiPsi.ts", '"SHA-256"'), ("web/src/lib/hybridCombiner.ts", "@noble/hashes/sha2.js"), ("web/src/lib/pinnedFetch.ts", 'crypto.subtle.digest("SHA-256"'), ("web/src/lib/clientAI.ts", "model_lib: spec.lib_sri")), oid="2.16.840.1.101.3.4.2.1"),
    CryptoAsset("sha-384", "SHA-384", "hash", "SHA-2", ("digest",),
                "The IKEv2 key schedule test; WebLLM's check of each model's config and tokenizer against their recorded SRI digests", "FIPS 180-4", (BROWSER,),
                (("web/src/lib/netkeys/ikev2.ts", "sha384"), ("web/src/lib/clientAI.ts", "config: spec.config_sri")), oid="2.16.840.1.101.3.4.2.2"),
    CryptoAsset("sha-512", "SHA-512", "hash", "SHA-2", ("digest",),
                "The IKEv2 key schedule test; the OPRF's suite", "FIPS 180-4", BOTH,
                (("web/src/lib/netkeys/ikev2.ts", "sha512"), ("src/qsh/qsmpc/oprf.py", "sha512")), oid="2.16.840.1.101.3.4.2.3"),
    CryptoAsset("shake256", "SHAKE256", "xof", "SHA-3", ("digest",),
                "Expands federated mask seeds; seeds the Toeplitz combiner", "FIPS 202", BOTH,
                (("web/src/lib/clientQFL.ts", "shake256"), ("web/src/lib/clientMcp.ts", "shake256")), oid="2.16.840.1.101.3.4.2.12"),
    CryptoAsset("hmac-sha256", "HMAC-SHA256", "mac", "HMAC", ("tag",),
                "The IKEv2 and WireGuard key schedule tests", "RFC 2104", (BROWSER,),
                (("web/src/lib/netkeys/ikev2.ts", "hmac"),), oid="1.2.840.113549.2.9"),
    CryptoAsset("blake2s-256", "BLAKE2s-256", "hash", None, ("digest",),
                "The WireGuard handshake test on the Validations page", "RFC 7693", (BROWSER,),
                (("web/src/lib/netkeys/wireguard.ts", "blake2s"),), oid="1.3.6.1.4.1.1722.12.2.2.8"),  # id-blake2s256 (RFC 7693 section 4)
    CryptoAsset("oprf-ristretto255", "OPRF(ristretto255, SHA-512)", "other", None, ("other",),
                "The private set intersection between two banks", "RFC 9497, mode 0x00", BOTH,
                (("web/src/lib/oprfPsi.ts", "ristretto255_oprf"), ("src/qsh/qsmpc/oprf.py", "ristretto255")), parameter_set="suite ristretto255-SHA512, mode 0x00 (OPRF); elements 32 bytes, outputs 64 (RFC 9497 section 4.1)",
                nist_quantum_level=0, classical_bits=128),
    CryptoAsset("ckks", "CKKS", "other", None, ("encrypt", "decrypt"),
                "Homomorphic evaluation of linear layers, of the square-activation students' convolution, square and dense layer, of the finance and telecom square networks' dense, square and dense layers, of the trained QCNN's readout as a linear form, and of the satellite QCNN's tree network stage by stage, on Microsoft SEAL (node-seal in the browser; TenSEAL, OpenFHE or HEonGPU in the full deployment)",
                "HomomorphicEncryption.org security standard (2018)", BOTH,
                (("web/src/lib/clientFHE.ts", "seal.SchemeType.ckks"), ("src/qsh/fhe/backends.py", "CKKS"), ("web/src/lib/clientQcnnCkks.ts", "evaluator.multiplyPlain"), ("src/qsh/qhe/qcnn_pauli.py", "enc.dot("),
                 ("web/src/lib/clientFedAgg.ts", "seal.SchemeType.ckks"), ("web/src/lib/clientHybridCnn.ts", "seal.SchemeType.ckks"),
                 ("web/src/lib/clientFHESquare.ts", "seal.SchemeType.ckks"), ("web/src/lib/clientFHESquare3d.ts", "seal.SchemeType.ckks"),
                 ("web/src/lib/clientQcnnTreeCkks.ts", "seal.SchemeType.ckks"), ("web/src/lib/clientFHESquareTabular.ts", "seal.SchemeType.ckks")),
                parameter_set="browser: N = 8192, coefficient moduli {60, 40, 40, 60} bits, scale 2^40; the square-activation students (BreastMNIST and the 3D nodules), by the set the reader picks: N = 8192, coefficient moduli {48, 34, 34, 34, 52} bits, scale 2^34, or N = 16384, coefficient moduli {60, 40, 40, 40, 60} bits, scale 2^40; the satellite QCNN's tree network, one row a slot: N = 16384, coefficient moduli {60, 40, 40, 40, 40, 40, 40, 60} bits, scale 2^40; the finance and telecom square networks, one row a slot: finance at N = 8192, coefficient moduli {48, 34, 34, 34, 52} bits, scale 2^34, telecom at N = 16384, coefficient moduli {60, 40, 40, 40, 60} bits, scale 2^40; the medical page's shared-key aggregation, NVIDIA FLARE's TenSEAL settings: N = 8192, coefficient moduli {60, 40, 40} bits, scale 2^40", classical_bits=128),
    CryptoAsset("ckks-threshold", "Threshold CKKS", "other", None, ("encrypt", "decrypt"),
                "The medical page's encrypted-aggregation comparison: four hospitals' collective key, their FedAvg updates summed under it, and each sum decrypted once by all four noise-flooded shares, on Lattigo v6.3.0 compiled to WebAssembly",
                "Mouchet, Troncoso-Pastoriza, Bossuat and Hubaux, PETS 2021 (multiparty RLWE); Cheon, Kim, Kim and Song, ASIACRYPT 2017", (BROWSER,),
                (("wasm/qsh-fedthresh/agg/agg.go", "ckks.NewParametersFromLiteral"), ("wasm/qsh-fedthresh/agg/agg.go", "multiparty.NewKeySwitchProtocol")),
                parameter_set="N = 8192, Q 2 x 60 bits; each share flooded with noise uniform on [-(2^f - 1), 2^f - 1] for the analytic worst-case bound 2^22.26: scale 2^80 with f = 51 (16 bits a share), or scale 2^100 with f = 75 (40 bits)", classical_bits=128),
    CryptoAsset("bgv-threshold", "Threshold BGV", "other", None, ("encrypt", "decrypt"),
                "The same comparison's exact row: the masks' own fixed-point integers encrypted under the four hospitals' collective key and each sum decrypted once by their shares, on Lattigo v6.3.0",
                "Brakerski, Gentry and Vaikuntanathan, ITCS 2012; Mouchet et al., PETS 2021", (BROWSER,),
                (("wasm/qsh-fedthresh/agg/agg.go", "bgv.NewParametersFromLiteral"),),
                parameter_set="N = 8192, Q 60+60+60+20 bits (inside the HE standard's post-quantum 202 at N = 8192), a 33-bit plaintext modulus, each share flooded uniformly with f = 163 (128 bits a share)", classical_bits=128),
    CryptoAsset("bgv-threshold-committee", "Threshold BGV (2 of 3)", "other", None, ("encrypt", "decrypt"),
                "The DeFi page's committee: three members' collective key, each holding a Shamir share of its secret, the borrower's balances encrypted under it, and each masked margin re-encrypted to the circuit's party by two members' flooded public-key-switch shares, once per ciphertext, on Lattigo v6.3.0",
                "Brakerski, Gentry and Vaikuntanathan, ITCS 2012; Mouchet et al., PETS 2021 (public-key switch); Mouchet, Bertrand and Hubaux, ePrint 2022/780 (t-out-of-N)", (BROWSER,),
                (("wasm/qsh-fedthresh/agg/committee.go", "multiparty.NewPublicKeySwitchProtocol"), ("wasm/qsh-fedthresh/agg/committee.go", "multiparty.NewThresholdizer")),
                parameter_set="N = 16384, Q 60+60+60+60+20 bits (inside the HE standard's post-quantum 411 at N = 16384), a 50-bit plaintext modulus, 2 of 3 members, each share flooded uniformly with f = 189 (128 bits a share)", classical_bits=128),
    CryptoAsset("bfv", "BFV", "other", None, ("encrypt", "decrypt"),
                "The medical page's noise-budget meter beside the square student: one ciphertext this tab makes, squared until its noise budget is spent, on Microsoft SEAL (node-seal)",
                "Brakerski, CRYPTO 2012; Fan and Vercauteren, ePrint 2012/144; HomomorphicEncryption.org security standard (2018)", (BROWSER,),
                (("web/src/lib/bfvMeter.ts", "seal.SchemeType.bfv"), ("web/src/lib/bfvMeter.ts", "BFV_DEMO_COEFF_BITS = [40, 40, 40, 41, 41]")),
                parameter_set="N = 8192, Q 40+40+40+41+41 bits (inside the HE standard's post-quantum 202 at N = 8192), a 20-bit batching plaintext prime", classical_bits=128),
    CryptoAsset("wrk17b", "WRK17b authenticated garbling", "other", None, ("other",),
                # Every use, and the discrete-log note left to the IR 8547 column, which says it (the content review of the
                # other pages, 2026-12-05).
                "The argmax, the ReLUs of the CNN, the MLP and the compact GNN, the PSI among banks, and the margin's sign on the DeFi page (every custody), on Polytune", "Wang, Ranellucci and Katz, CCS 2017", (BROWSER,),
                (("web/src/lib/clientMPC.ts", "WRK17b"), ("wasm/qsh-mpc/Cargo.toml", "polytune")), nist_quantum_level=0,
                parameter_set="two parties; 128-bit wire labels; statistical security parameter 40 (Polytune at the pinned "
                              "commit 0ceb86e: src/block.rs, src/mpc/faand.rs RHO)"),
    CryptoAsset("shamir", "Shamir secret sharing", "other", None, ("other",),
                "The non-linear layers in the full deployment, on MPyC", "Shamir, CACM 1979", (FULL,),
                (("src/qsh/benchmark/classical_mpc_fhe.py", "mpyc-shamir"),),
                parameter_set="3 parties, threshold 1 (an honest majority), statistical security parameter 40, MPyC's "
                              "secure fixed point (config benchmark.mpc_parties, mpc_threshold, mpc_sec_param)"),
    CryptoAsset("csprng", "Platform CSPRNG", "drbg", None, ("generate",),
                "Masks, shuffles and nonces: Web Crypto getRandomValues in the browser", "W3C Web Cryptography API", (BROWSER,),
                (("web/src/lib/csprng.ts", "getRandomValues"),)),
)

#: Names a crypto library exports that are not algorithms. The test treats any other import from these libraries as a primitive that needs an entry.
TS_UTILITY_IMPORTS = frozenset({"bytesToHex", "concatBytes", "equalBytes", "hexToBytes", "utf8ToBytes", "randomBytes", "numberToBytesBE", "bytesToNumberBE"})

#: Each algorithm imported from a crypto library, by the name it is imported under, and the entry that accounts for it.
TS_IMPORTS = {
    "ml_kem768": "ml-kem-768", "ml_kem1024": "ml-kem-1024", "ml_dsa44": "ml-dsa-44", "ml_dsa65": "ml-dsa-65", "ml_dsa87": "ml-dsa-87", "x25519": "x25519", "p256": "ecdh-p256",
    "hkdf": "hkdf-sha256", "hmac": "hmac-sha256", "sha256": "sha-256", "sha384": "sha-384", "sha512": "sha-512", "shake256": "shake256",
    "blake2s": "blake2s-256", "chacha20poly1305": "chacha20-poly1305", "ristretto255": "oprf-ristretto255", "ristretto255_hasher": "oprf-ristretto255",
    "ristretto255_oprf": "oprf-ristretto255",
}
PY_IMPORTS = {"X25519PrivateKey": "x25519", "X25519PublicKey": "x25519", "AESGCM": "aes-256-gcm", "HKDF": "hkdf-sha256"}
PY_HASHLIB = {"sha256": "sha-256", "sha512": "sha-512", "shake_256": "shake256"}
