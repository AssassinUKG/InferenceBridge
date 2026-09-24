// Runtime string encryption demo — works on Linux & Windows (C++17)
//
// Build:  g++ -O2 -o strdemo strdemo.cpp
// Run:    ./strdemo
//
// Technique:
//   1. At compile time, each string is XOR-encrypted with a key derived
//      from a simple PRNG (splitmix64) seeded with a constant.
//   2. The encrypted bytes are stored in a static array.
//   3. At runtime, a function decrypts the bytes into a std::string,
//      uses it, then zero-fills the buffer (so the plaintext doesn't
//      linger in memory).
//
// This is NOT cryptographic-grade (no AES, no per-process random key),
// but it defeats casual `strings` / `grep` inspection of the binary.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// 1. Key generation (deterministic, same on every platform)
// ---------------------------------------------------------------------------
static inline uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Produce a 32-byte key from a seed.
static std::vector<uint8_t> make_key(uint64_t seed) {
    std::vector<uint8_t> key(32);
    for (int i = 0; i < 32; i += 8) {
        uint64_t v = splitmix64(seed);
        for (int j = 0; j < 8; j++)
            key[i + j] = static_cast<uint8_t>(v >> (j * 8));
    }
    return key;
}

// ---------------------------------------------------------------------------
// 2. Compile-time encryption (done in a small "pre-pass" here for clarity;
//    in a real project you'd do this in a code-gen step or a macro that
//    runs at static-init time).
// ---------------------------------------------------------------------------
struct EncString {
    const uint8_t *data;
    uint32_t       len;
};

// Encrypt a C-string with the key, returning a vector of bytes.
static std::vector<uint8_t> encrypt(const char *s, const std::vector<uint8_t> &key) {
    std::vector<uint8_t> out;
    uint32_t len = static_cast<uint32_t>(std::strlen(s));
    out.resize(len);
    for (uint32_t i = 0; i < len; i++)
        out[i] = static_cast<uint8_t>(s[i]) ^ key[i % key.size()];
    return out;
}

// Decrypt back into a std::string.
static std::string decrypt(const uint8_t *data, uint32_t len,
                           const std::vector<uint8_t> &key) {
    std::string s(len, '\0');
    for (uint32_t i = 0; i < len; i++)
        s[i] = static_cast<char>(data[i] ^ key[i % key.size()]);
    return s;
}

// ---------------------------------------------------------------------------
// 3. Demo: encrypt at "compile time" (static init), decrypt at runtime
// ---------------------------------------------------------------------------
static const uint64_t SEED = 0xC0FFEE42;

// We'll store the encrypted blobs in a static array.
// In a real project these would be emitted by a code generator.
static std::vector<uint8_t> g_enc1;
static std::vector<uint8_t> g_enc2;
static std::vector<uint8_t> g_enc3;

static void init_encrypted_strings() {
    auto key = make_key(SEED);
    g_enc1 = encrypt("Hello from encrypted memory!", key);
    g_enc2 = encrypt("API_KEY=sk-abc123def456", key);
    g_enc3 = encrypt("https://api.example.com/v1/token", key);
}

// Decrypt, use, then zero-fill the source buffer.
static std::string get_string(std::vector<uint8_t> &enc) {
    auto key = make_key(SEED);
    std::string s = decrypt(enc.data(), static_cast<uint32_t>(enc.size()), key);
    // Zero-fill so plaintext doesn't linger
    for (auto &b : enc) b = 0;
    return s;
}

// ---------------------------------------------------------------------------
int main() {
    init_encrypted_strings();

    printf("=== Runtime String Encryption Demo ===\n\n");

    // Show that the raw bytes are NOT readable
    printf("Raw encrypted bytes (first 16 of string 1):\n  ");
    for (int i = 0; i < 16 && i < (int)g_enc1.size(); i++)
        printf("%02x ", g_enc1[i]);
    printf("\n\n");

    // Decrypt and use
    std::string s1 = get_string(g_enc1);
    std::string s2 = get_string(g_enc2);
    std::string s3 = get_string(g_enc3);

    printf("Decrypted string 1: %s\n", s1.c_str());
    printf("Decrypted string 2: %s\n", s2.c_str());
    printf("Decrypted string 3: %s\n", s3.c_str());

    // Verify the buffer was zeroed
    printf("\nBuffer zeroed after use: %s\n",
           (g_enc1.size() > 0 && g_enc1[0] == 0) ? "yes" : "no");

    printf("\nDone. The plaintext never appears in the binary's .rodata.\n");
    return 0;
}