// SPDX-License-Identifier: Apache-2.0

fn main() {
    println!("cargo:rerun-if-changed=csrc/stb_media.c");
    cc::Build::new()
        .file("csrc/stb_media.c")
        .include("csrc")
        .opt_level(2)
        .warnings(false)
        .compile("konyok_media_stb");
}
