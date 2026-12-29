// Build script for gpt_sovits_rs.
//
// When the `mlx` feature is enabled (macOS only), this script:
// 1. Builds the mlx-c library from the git submodule via CMake
// 2. Emits linker directives for mlx-c, MLX, Metal, and system frameworks

fn main() {
    println!("cargo:rustc-check-cfg=cfg(libtorch_cuda)");
    #[cfg(feature = "tch-backend")]
    link_cuda();

    #[cfg(feature = "mlx")]
    build_mlx();
}

#[cfg(feature = "tch-backend")]
fn link_cuda() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    // torch-sys resolves both LIBTORCH and LIBTORCH_USE_PYTORCH installs.
    // CUDA kernels register at library load time, without a direct symbol
    // reference from our binaries. Linux --as-needed can otherwise drop them.
    if let Some(dir) = std::env::var_os("DEP_TCH_LIBTORCH_LIB") {
        let dir = std::path::Path::new(&dir);
        // Watch the directory even in CPU builds so installing the CUDA
        // variant under the same prefix invalidates our previous detection.
        println!("cargo:rerun-if-changed={}", dir.display());
        let cuda = dir.join("libtorch_cuda.so");
        if cuda.is_file() {
            println!("cargo:rerun-if-changed={}", cuda.display());
            println!("cargo:rustc-cfg=libtorch_cuda");
            println!(
                "cargo:rustc-link-arg=-Wl,--push-state,--no-as-needed,-ltorch_cuda,--pop-state"
            );
        }
    }
}

#[cfg(feature = "mlx")]
fn build_mlx() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os != "macos" {
        panic!("The `mlx` feature is only supported on macOS. Current target OS: {target_os}");
    }
    if target_arch != "aarch64" {
        eprintln!(
            "Warning: MLX is optimized for Apple Silicon (aarch64). \
             Current target arch: {target_arch}. Metal GPU acceleration may not be available."
        );
    }

    // A directory that already holds lib/libmlxc.a and lib/libmlx.a (the
    // `out` directory of an earlier build) skips the CMake build. Useful for
    // CI caches and for several checkouts sharing one MLX build.
    println!("cargo:rerun-if-env-changed=MLX_C_PREBUILT");
    if let Some(prebuilt) = std::env::var_os("MLX_C_PREBUILT") {
        let lib_dir = std::path::PathBuf::from(prebuilt).join("lib");
        if !lib_dir.join("libmlxc.a").exists() || !lib_dir.join("libmlx.a").exists() {
            panic!(
                "MLX_C_PREBUILT is set but {} lacks libmlxc.a or libmlx.a",
                lib_dir.display()
            );
        }
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        link_mlx();
        return;
    }

    let mlx_c_dir = std::path::PathBuf::from("mlx-c");
    if !mlx_c_dir.join("CMakeLists.txt").exists() {
        panic!(
            "mlx-c submodule not found. Please run:\n\
             \n\
             git submodule update --init --recursive\n\
             \n\
             to clone the mlx-c dependency."
        );
    }

    // Build mlx-c via CMake
    let dst = cmake::Config::new(&mlx_c_dir)
        .define("MLX_BUILD_TESTS", "OFF")
        .define("MLX_BUILD_EXAMPLES", "OFF")
        .define("MLX_BUILD_BENCHMARKS", "OFF")
        .define("BUILD_SHARED_LIBS", "OFF")
        .build();

    // Link paths
    let lib_dir = dst.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    // Also check lib64 (some CMake configs use this)
    let lib64_dir = dst.join("lib64");
    if lib64_dir.exists() {
        println!("cargo:rustc-link-search=native={}", lib64_dir.display());
    }

    link_mlx();

    // Rerun if mlx-c sources change
    println!("cargo:rerun-if-changed=mlx-c/CMakeLists.txt");
    println!("cargo:rerun-if-changed=mlx-c/mlx/c/");
}

#[cfg(feature = "mlx")]
fn link_mlx() {
    // Link mlx-c and mlx static libraries
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");

    // Link macOS system frameworks required by MLX
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");

    // Link C++ standard library
    println!("cargo:rustc-link-lib=c++");
}
