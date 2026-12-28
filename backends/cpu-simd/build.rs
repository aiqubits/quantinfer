fn main() {
    println!("cargo:rerun-if-changed=src/amx.c");
    #[cfg(feature = "amx")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
    {
        cc::Build::new()
            .file("src/amx.c")
            .flag_if_supported("-std=c11")
            // Block scaling matches Rust FP32 VNNI bit-for-bit.
            .flag("-ffp-contract=off")
            .compile("quantinfer_amx");
    }
}
