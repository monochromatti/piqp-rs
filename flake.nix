{
  description = "Proximal interior-point solver for convex quadratic programs";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/419fe0f449b3fbe3bdd53d9840288db4509ec32e";
  inputs.rust-overlay = {
    url = "github:oxalica/rust-overlay";
    inputs.nixpkgs.follows = "nixpkgs";
  };
  inputs.crane.url = "github:ipetkov/crane";
  outputs = { self, nixpkgs, rust-overlay, crane }: let
    systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
    rustFor = system: let
      pkgs = import nixpkgs { inherit system; overlays = [ rust-overlay.overlays.default ]; };
      toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
      craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
    in { inherit pkgs toolchain craneLib; };
  in {
    devShells = nixpkgs.lib.genAttrs systems (system: let
      r = rustFor system;
      pkgs = r.pkgs;
    in {
      default = pkgs.mkShell {
        packages = [ r.toolchain pkgs.cargo-nextest pkgs.uv ];
        RUSTUP_TOOLCHAIN = "${r.toolchain}";
      };
    });
    packages = nixpkgs.lib.genAttrs systems (system: let
      r = rustFor system;
      package = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).package;
      common = {
        src = r.craneLib.cleanCargoSource ./.;
        pname = package.name;
        inherit (package) version;
        strictDeps = true;
      };
      cargoArtifacts = r.craneLib.buildDepsOnly common;
    in rec {
      piqp = r.craneLib.buildPackage (common // { inherit cargoArtifacts; });
      default = piqp;
    });
  };
}
