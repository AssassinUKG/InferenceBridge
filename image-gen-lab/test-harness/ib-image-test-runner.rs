use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn argument_value(arguments: &[String], name: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == name)
        .and_then(|index| arguments.get(index + 1))
        .cloned()
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320_u32 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1_u32;
    let mut b = 0_u32;
    for byte in bytes {
        a = (a + u32::from(*byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn write_chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    output.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_store(bytes: &[u8]) -> Vec<u8> {
    let mut output = vec![0x78, 0x01];
    let mut offset = 0;
    while offset < bytes.len() {
        let length = (bytes.len() - offset).min(u16::MAX as usize);
        let final_block = offset + length == bytes.len();
        output.push(if final_block { 1 } else { 0 });
        let length = length as u16;
        output.extend_from_slice(&length.to_le_bytes());
        output.extend_from_slice(&(!length).to_le_bytes());
        output.extend_from_slice(&bytes[offset..offset + usize::from(length)]);
        offset += usize::from(length);
    }
    output.extend_from_slice(&adler32(bytes).to_be_bytes());
    output
}

fn write_test_png(path: &Path, width: u32, height: u32) -> io::Result<()> {
    let row_bytes = width as usize * 3;
    let mut pixels = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height {
        pixels.push(0);
        for x in 0..width {
            pixels.push(((x * 255) / width.max(1)) as u8);
            pixels.push(((y * 255) / height.max(1)) as u8);
            pixels.push(96);
        }
    }

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &zlib_store(&pixels));
    write_chunk(&mut png, b"IEND", &[]);
    fs::write(path, png)
}

fn main() {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let prompt = argument_value(&arguments, "-p").unwrap_or_default();
    let output = argument_value(&arguments, "--output")
        .map(PathBuf::from)
        .expect("--output is required");
    let width = argument_value(&arguments, "-W")
        .and_then(|value| value.parse().ok())
        .unwrap_or(1024);
    let height = argument_value(&arguments, "-H")
        .and_then(|value| value.parse().ok())
        .unwrap_or(1024);

    if prompt.contains("[test:crash]") {
        eprintln!("simulated native image runner crash");
        std::process::exit(17);
    }
    if prompt.contains("[test:oom]") {
        eprintln!("CUDA error: out of memory while allocating image tensors");
        std::process::exit(42);
    }
    if prompt.contains("[test:invalid]") {
        fs::write(output, vec![b'x'; 64]).expect("write invalid test output");
        return;
    }
    if prompt.contains("[test:cancel]") || prompt.contains("[test:timeout]") {
        for tick in 0..600 {
            let step = (tick / 10 + 1).min(49);
            eprint!("\r  |================> | {step}/50 - 0.10s/it");
            let _ = io::stderr().flush();
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    for step in [1, 25, 50] {
        eprint!("\r  |================> | {step}/50 - 0.01s/it");
        let _ = io::stderr().flush();
    }
    write_test_png(&output, width, height).expect("write valid test PNG");
}
