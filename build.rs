use std::env;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shaders");

    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    bevy_shader_kit_build::emit_shader_registration(
        &Path::new(&manifest).join("src").join("shaders"),
        &Path::new(&manifest).join("src").join("generated_shaders.rs"),
        "register_water_shaders",
        true,
    )
    .expect("the generated shader registration is writable");
}
