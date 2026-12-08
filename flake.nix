{
  description = "big-ai-devel";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay.url = "github:oxalica/rust-overlay";
    rust-overlay.inputs.nixpkgs.follows = "nixpkgs";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
          config.allowUnfree = true;
        };

        rust = pkgs.rust-bin.stable."1.92.0".default.override {
          extensions = [ "rust-src" "rust-analyzer" "clippy" ];
        };
      in {
        devShells.default = pkgs.mkShell {
          name = "big-ai-devel";

          buildInputs = with pkgs; [
            cargo-watch
            cargo-audit
            llvmPackages.libclang
            llvmPackages.clang
            vulkan-headers
            vulkan-loader
            vulkan-validation-layers
            shaderc
            cmake
            # Needed by the history features: sqlite_hist links libsqlite3,
            # mssql_hist builds openssl-sys; both are found through pkg-config.
            pkg-config
            sqlite
            openssl
            rust
          ];

          shellHook = ''
            source $HOME/.profile
            if [ -e ~/.nixpkgs/shellhook.sh ]; then . ~/.nixpkgs/shellhook.sh; fi
            export MAGIC_DB=${pkgs.file}/share/misc/magic.mgc;
            export LIBCLANG_PATH="${pkgs.llvmPackages.libclang.lib}/lib";
            CLANG_RESOURCE_INCLUDE=$(ls -d ${pkgs.llvmPackages.clang-unwrapped.lib}/lib/clang/*/include 2>/dev/null | head -1)
            export BINDGEN_EXTRA_CLANG_ARGS="-isystem ${pkgs.llvmPackages.clang-unwrapped}/resource-root/include -isystem $CLANG_RESOURCE_INCLUDE -isystem ${pkgs.glibc.dev}/include";
            export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${pkgs.gcc}/bin/gcc";
            export VULKAN_SDK="${pkgs.vulkan-headers}";
            export VK_LAYER_PATH="${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
            export TMPDIR="$HOME/.cache/nix-shell-tmp"
            mkdir -p "$TMPDIR"
            chmod 755 "$TMPDIR"
            export RA_LOG_DIR="$TMPDIR/rust-analyzer"
            mkdir -p "$RA_LOG_DIR"

            echo "Development environment ready!"
            echo "Rust tools:"
            echo "  - 'cargo check'
            echo "  - 'cargo clippy'
            echo "  - 'cargo audit' to check for security vulnerabilities in dependencies"
          '';
        };
      });
}
