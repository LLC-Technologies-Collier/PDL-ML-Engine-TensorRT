use strict;
use warnings;
use ExtUtils::MakeMaker;

WriteMakefile(
  NAME          => 'PDL::ML::Engine::TensorRT',
  DISTNAME      => 'PDL-ML-Engine-TensorRT',
  VERSION_FROM  => 'lib/PDL/ML/Engine/TensorRT.pm',
  ABSTRACT_FROM => 'lib/PDL/ML/Engine/TensorRT.pm',
  AUTHOR        => 'C.J. Collier <cjac@google.com>',
  LICENSE       => 'perl_5',
  MIN_PERL_VERSION => '5.016',
  PREREQ_PM     => { 'Alien::TensorRT' => 0 },
  TEST_REQUIRES => { 'Test::More' => '0.96' },
  META_MERGE => {
    'meta-spec' => { version => 2 },
    resources => {
      repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT' },
      bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT/issues' },
    },
  },
);
