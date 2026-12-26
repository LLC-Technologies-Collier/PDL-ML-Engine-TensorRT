use strict;
use warnings;
use ExtUtils::MakeMaker;
use ExtUtils::CppGuess;
use File::Spec;
use Alien::TensorRT;
use PDL::Core::Dev;

sub _find_vcvars64 {
  return $ENV{VCVARS64} if $ENV{VCVARS64} && -f $ENV{VCVARS64};
  my @cands = (
    'C:/BuildTools/VC/Auxiliary/Build/vcvars64.bat',
    glob('C:/Program Files/Microsoft Visual Studio/2022/*/VC/Auxiliary/Build/vcvars64.bat'),
    glob('C:/Program Files (x86)/Microsoft Visual Studio/2022/*/VC/Auxiliary/Build/vcvars64.bat'),
    glob('C:/Program Files/Microsoft Visual Studio/18/*/VC/Auxiliary/Build/vcvars64.bat'),
  );
  for my $p (@cands) {
    return $p if defined $p && -f $p;
  }
  return;
}

my $cflags   = Alien::TensorRT->cflags // '';
my $libs     = Alien::TensorRT->libs   // '-lnvinfer -lnvonnxparser -lcudart';
my $guess    = ExtUtils::CppGuess->new;
my %cpp_opts = $guess->makemaker_options;
my $cxx      = $guess->compiler_command || 'g++';
my $cxxflags = ($cpp_opts{CCFLAGS} // '') . ' -std=c++17';

my $win_msvc_bridge = 0;
my ($vcvars64, $win_bridge_dll, $win_inc_flags, $win_libpaths, $win_lib_files);
if ($^O eq 'MSWin32' && $cxx !~ /\bcl(?:\.exe)?\z/i) {
  $vcvars64 = _find_vcvars64();
  if ($vcvars64) {
    $win_msvc_bridge = 1;
    $win_bridge_dll  = 'blib/arch/auto/PDL/ML/Engine/TensorRT/pdl_trt_bridge.dll';
    my @incs = ($cflags =~ /-I(\S+)/g);
    $win_inc_flags = join(' ', map { qq{/I"$_"} } @incs);
    my @ldirs = ($libs =~ /-L(\S+)/g);
    $win_libpaths = join(' ', map { my $p = $_; $p =~ s{/}{\\}g; qq{/LIBPATH:"$p"} } @ldirs);
    my @lfiles = map { "${_}.lib" } ($libs =~ /-l(\S+)/g);
    $win_lib_files = join(' ', @lfiles);
  }
}

WriteMakefile(
  NAME          => 'PDL::ML::Engine::TensorRT',
  DISTNAME      => 'PDL-ML-Engine-TensorRT',
  VERSION_FROM  => 'lib/PDL/ML/Engine/TensorRT.pm',
  ABSTRACT_FROM => 'lib/PDL/ML/Engine/TensorRT.pm',
  AUTHOR        => 'C.J. Collier <cjac@google.com>',
  LICENSE       => 'perl_5',
  CONFIGURE_REQUIRES => { 'Alien::TensorRT' => '0.011', 'ExtUtils::CppGuess' => '0.26', 'PDL' => '2.093' },
  PREREQ_PM     => { 'PDL' => '2.093' },
  INC           => $win_msvc_bridge
                     ? ('-I. ' . PDL::Core::Dev::PDL_INCLUDE())
                     : ('-I. ' . PDL::Core::Dev::PDL_INCLUDE() . ' ' . $cflags),
  LIBS          => $win_msvc_bridge
                     ? ['']
                     : [ $libs . ' ' . ($guess->linker_flags || '-lstdc++') ],
  ($win_msvc_bridge ? (dynamic_lib => { OTHERLDFLAGS => $win_bridge_dll }) : ()),
  XS            => { 'TensorRT.xs' => 'TensorRT.c' },
  OBJECT        => $win_msvc_bridge ? 'TensorRT$(OBJ_EXT)' : 'TensorRT$(OBJ_EXT) trt_bridge$(OBJ_EXT)',
  clean         => { FILES => '*.o *.obj *.exp *.lib TensorRT.c TensorRT.bs' },
  META_MERGE    => {
    'meta-spec' => { version => 2 },
    resources   => {
      repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT' },
      bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT/issues' },
    },
  },
);

package MY;
sub postamble {
  my $pdldoc = PDL::Core::Dev->can('pdldoc_add') ? PDL::Core::Dev::pdldoc_add() : '';
  if ($win_msvc_bridge) {
    (my $vc_win  = $vcvars64)       =~ s{/}{\\}g;
    (my $dll_win = $win_bridge_dll) =~ s{/}{\\}g;
    open my $bfh, '>', '_build_trt_bridge.bat'
      or die "Cannot write _build_trt_bridge.bat: $!\n";
    print {$bfh} "\@echo off\r\n";
    print {$bfh} "call \"$vc_win\" >nul\r\n";
    print {$bfh} "if errorlevel 1 exit /b 1\r\n";
    print {$bfh} "cl /nologo /LD /O2 /EHsc /std:c++17 /MD /DPDL_TRT_BRIDGE_EXPORTS /I. $win_inc_flags trt_bridge.cc /link $win_libpaths $win_lib_files /OUT:\"$dll_win\"\r\n";
    close $bfh;
    return $pdldoc . <<"MAKE";
$win_bridge_dll: trt_bridge.cc trt_bridge.h _build_trt_bridge.bat
\t\$(NOECHO) \$(MKPATH) blib/arch/auto/PDL/ML/Engine/TensorRT
\tcmd /c _build_trt_bridge.bat

\$(INST_DYNAMIC): $win_bridge_dll
MAKE
  }
  return $pdldoc . <<"MAKE";
trt_bridge\$(OBJ_EXT): trt_bridge.cc trt_bridge.h
\t$cxx $cxxflags -O2 -fPIC $cflags -I. -c trt_bridge.cc -o trt_bridge\$(OBJ_EXT)
MAKE
}
