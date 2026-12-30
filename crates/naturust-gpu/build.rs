use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NATURUST_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_cuda(&out_dir);
    }

    if env::var_os("CARGO_FEATURE_VULKAN").is_some() {
        build_vulkan(&out_dir);
    }
}

fn build_cuda(out_dir: &Path) {
    println!("cargo:rerun-if-changed=kernels/naturust.cu");

    let cuda_path = env::var_os("CUDA_PATH").map(PathBuf::from);
    let nvcc = cuda_path
        .as_ref()
        .map(|p| {
            let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
            p.join("bin").join(exe)
        })
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "nvcc.exe" } else { "nvcc" }));

    let arch = env::var("NATURUST_CUDA_ARCH").unwrap_or_else(|_| "compute_80".to_string());
    let ptx_out = out_dir.join("naturust_kernels.ptx");

    let status = Command::new(&nvcc)
        .args([
            "-ptx",
            "-O3",
            "-std=c++17",
            &format!("-arch={arch}"),
            "-o",
        ])
        .arg(&ptx_out)
        .arg("kernels/naturust.cu")
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));

    assert!(
        status.success(),
        "nvcc failed to compile kernels/naturust.cu (exit status: {status})"
    );

    if let Some(root) = cuda_path {
        let lib_dir = if cfg!(windows) {
            root.join("lib").join("x64")
        } else {
            root.join("lib64")
        };
        if lib_dir.exists() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
    }
    println!("cargo:rustc-link-lib=cuda");
}

fn build_vulkan(out_dir: &Path) {
    let shaders = [
        ("shaders/step_models.comp", "step_models.spv"),
        ("shaders/vertex_map.comp", "vertex_map.spv"),
    ];
    for (src, _) in &shaders {
        println!("cargo:rerun-if-changed={src}");
    }

    let vk_sdk = env::var_os("VULKAN_SDK").map(PathBuf::from);
    let glslc = vk_sdk
        .as_ref()
        .map(|p| {
            let bin = if cfg!(windows) { "Bin" } else { "bin" };
            let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
            p.join(bin).join(exe)
        })
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "glslc.exe" } else { "glslc" }));

    for (src, dst) in &shaders {
        let spv_out = out_dir.join(dst);
        let status = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O", src, "-o"])
            .arg(&spv_out)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke glslc ({}): {e}", glslc.display()));
        assert!(
            status.success(),
            "glslc failed to compile {src} (exit status: {status})"
        );
    }

    if let Some(root) = vk_sdk {
        let lib_dir = if cfg!(windows) {
            root.join("Lib")
        } else {
            root.join("lib")
        };
        if lib_dir.exists() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
    }
    let lib_name = if cfg!(windows) { "vulkan-1" } else { "vulkan" };
    println!("cargo:rustc-link-lib={lib_name}");
}
