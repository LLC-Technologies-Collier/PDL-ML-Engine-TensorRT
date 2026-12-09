use strict;
use warnings;
use Test::More;
use Test::PDL::ML;
use PDL::LiteF;
use PDL::ML::Engine::TensorRT;

my $class = 'PDL::ML::Engine::TensorRT';

for my $meth (qw(
    engine_name backend_version available_devices integer_type
    load device inputs outputs run predict CLONE_SKIP
)) {
    can_ok($class, $meth);
}

is($class->engine_name, 'tensorrt', 'engine_name is tensorrt');
ok(defined $class->backend_version && length $class->backend_version, 'backend_version is non-empty');
my @devs = $class->available_devices;
ok(scalar(@devs) >= 1, 'available_devices returns at least one device');
isa_ok($class->integer_type, 'PDL::Type', 'integer_type returns PDL::Type');
is($class->CLONE_SKIP, 1, 'CLONE_SKIP returns 1');

eval { $class->load('/nonexistent/model.engine', device => 'bogus_device_xyz') };
ok($@, 'load() croaks on unavailable device');

if (my $model = $ENV{PDL_ML_TENSORRT_MODEL}) {
    is_runner_compliant(
        $class,
        model_path   => $model,
        sample_input => float([1.5, 2.5, 3.5]),
        load_opts    => { device => 'cuda:0' },
    );
}

done_testing();
