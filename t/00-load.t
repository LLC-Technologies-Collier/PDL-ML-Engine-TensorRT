use strict;
use warnings;
use Test::More;
use_ok('PDL::ML::Engine::TensorRT');
my $obj = PDL::ML::Engine::TensorRT->new;
isa_ok($obj, 'PDL::ML::Engine::TensorRT');
done_testing;
