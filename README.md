# PDL::ML::Engine::TensorRT

NVIDIA TensorRT GPU inference engine for PDL::ML.

## Prerequisites

- **Perl 5.16+**
- **`PDL`** (>= 2.080)
- **NVIDIA CUDA + TensorRT SDK + `Alien::TensorRT`** (installed separately from the vendor SDK)

### OS Package Quick-Start

#### Debian / Ubuntu (`apt`)
```bash
sudo apt-get update
sudo apt-get install -y perl cpanminus pkg-config gcc g++ make pdl libcrypt-dev libextutils-cppguess-perl
```

#### RHEL / Rocky Linux / Fedora (`dnf`)
```bash
sudo dnf install -y dnf-plugins-core epel-release
sudo dnf config-manager --set-enabled crb 2>/dev/null || true
sudo dnf install --enablerepo=epel -y perl perl-core perl-App-cpanminus perl-LWP-Protocol-https pkgconfig gcc gcc-c++ make perl-PDL
```

#### macOS (`brew`)
Install Xcode Command Line Tools (`xcode-select --install`), then:
```bash
brew install perl cpanm pkg-config
```

#### Windows (Strawberry Perl + Visual Studio Build Tools + NVIDIA TensorRT)
Official NVIDIA TensorRT Windows archives (`TensorRT-10.*.Windows.win10.cuda-*.zip`)
export the MSVC C++ ABI. On `MSWin32`, `Makefile.PL` automatically compiles
`trt_bridge.cc` into `pdl_trt_bridge.dll` with MSVC `cl.exe` (via `vcvars64.bat`)
and links Strawberry Perl's MinGW `TensorRT.xs.dll` against the pure `extern "C"`
bridge DLL.

1. Install Strawberry Perl (5.40+ PDL Edition) and Visual Studio 2022 Build Tools
   (`Microsoft.VisualStudio.Workload.VCTools` + Windows SDK).
2. Install NVIDIA CUDA Toolkit (`cuda_cudart`, `cuda_cccl`, `libcublas`) to
   `C:\opt\cuda12` (or set `CUDA_PATH`) and unpack NVIDIA TensorRT 10.x Windows
   ZIP to `C:\opt\tensorrt` (or set `TENSORRT_ROOT`).
3. Build and test:
```cmd
set TENSORRT_ROOT=C:\opt\tensorrt
set CUDA_PATH=C:\opt\cuda12
set PATH=C:\opt\tensorrt\lib;C:\opt\tensorrt\bin;C:\opt\cuda12\bin;%PATH%
cpanm Alien::TensorRT
perl Makefile.PL
gmake
gmake test
gmake install
```

## Installation

### From CPAN
```bash
cpanm PDL::ML::Engine::TensorRT
```

### From Source
From the `PDL/PDL-ML-Engine-TensorRT/` directory:
```bash
cpanm --installdeps .
perl Makefile.PL
make
make test
sudo make install
```

## Usage

```perl
use PDL::ML::Engine::TensorRT;
```

Run `perldoc PDL::ML::Engine::TensorRT` for full API documentation and examples.

## Documentation & Support

- **Perldoc:** `perldoc PDL::ML::Engine::TensorRT`
- **MetaCPAN:** <https://metacpan.org/release/PDL-ML-Engine-TensorRT>
- **Issues:** <https://github.com/PDLPorters/PDL-ML-Engine-TensorRT/issues>

## License

Copyright (c) 2026 Google LLC and contributors.

This library is free software; you can redistribute it and/or modify it under
the same terms as Perl itself (the Artistic License 1.0 or the GNU General
Public License version 1 or later).
