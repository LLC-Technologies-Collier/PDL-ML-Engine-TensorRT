package PDL::ML::Engine::TensorRT;

use 5.016;
use strict;
use warnings;
use Carp         qw(croak);
use Scalar::Util qw(blessed);
use PDL::LiteF;
use XSLoader;

our $VERSION = '0.015';

BEGIN {
  if ($^O eq 'MSWin32') {
    if (eval { require DynaLoader; require File::Spec; 1 }) {
      my @dirs;
      if (eval { require Alien::TensorRT; 1 }) {
        my $libs = Alien::TensorRT->libs // '';
        for my $d ($libs =~ /-L(\S+)/g) {
          $d =~ s/\A"(.*)"\z/$1/;
          push @dirs, $d if -d $d;
          my $bin = File::Spec->catdir($d, File::Spec->updir, 'bin');
          push @dirs, $bin if -d $bin;
        }
      }
      for my $r (grep { defined && -d $_ } ($ENV{TENSORRT_ROOT}, 'C:/opt/tensorrt', $ENV{CUDA_PATH}, 'C:/opt/cuda')) {
        for my $sub (qw(bin lib lib/x64)) {
          my $d = File::Spec->catdir($r, $sub);
          push @dirs, $d if -d $d;
        }
      }
      for my $d (@dirs) {
        if (CORE::index(lc($ENV{PATH} // ''), lc($d)) < 0) {
          $ENV{PATH} = $d . ';' . ($ENV{PATH} // '');
        }
      }
      for my $inc (@INC) {
        next if ref $inc;
        my $bridge = File::Spec->catfile(
          $inc, 'auto', 'PDL', 'ML', 'Engine', 'TensorRT', 'pdl_trt_bridge.dll',
        );
        if (-f $bridge) {
          DynaLoader::dl_load_file($bridge);
          last;
        }
      }
    }
  }
}

XSLoader::load('PDL::ML::Engine::TensorRT', $VERSION);

sub engine_name       { return 'tensorrt'; }
sub backend_version   { return $VERSION; }
sub available_devices { return ('cuda'); }
sub integer_type      { return PDL::long(); }

my %CODE_TO_PDL_TYPE = (
  1 => \&PDL::float,
  2 => \&PDL::long,
  3 => \&PDL::longlong,
  4 => \&PDL::sbyte,
  5 => \&PDL::byte,
  6 => \&PDL::byte,
);

sub _code_to_pdl_type {
  my ($code) = @_;
  my $ctor = $CODE_TO_PDL_TYPE{$code} || \&PDL::float;
  return $ctor->();
}

sub _convert_to_type {
  my ($pdl, $type) = @_;
  return $pdl->convert($type)->sever;
}

sub load {
  my ($class, $path, %opts) = @_;
  croak 'Usage: PDL::ML::Engine::TensorRT->load($path, %opts)'
    unless defined $path && length $path;

  my $req = $opts{device} // 'auto';
  my ($device, $dev_id);
  if ($req eq 'auto' || $req eq 'cuda') {
    $device = 'cuda:0';
    $dev_id = 0;
  } elsif ($req =~ /\Acuda:([0-9]+)\z/) {
    $device = "cuda:$1";
    $dev_id = int($1);
  } else {
    croak "Device '$req' is not available on PDL::ML::Engine::TensorRT (available: cuda)";
  }

  _xs_set_device($dev_id) if $dev_id > 0;
  my $self = $class->new(engine => $path);
  $self->{device}    = $device;
  $self->{out_nelem} = $opts{out_nelem} if defined $opts{out_nelem};
  return $self;
}

sub new {
  my ($class, %args) = @_;
  croak 'engine => $path is required' unless defined $args{engine};
  my $ptr = _xs_load($args{engine});
  return bless { _ptr => $ptr, engine => $args{engine}, device => 'cuda:0' }, $class;
}

sub device { return $_[0]->{device} // 'cuda:0'; }

sub run_dlpack {
  my ($self, $in_capsules, $out_specs) = @_;
  croak 'in_capsules hashref required' unless ref($in_capsules) eq 'HASH';
  require PDL::ML::NDArray;
  my %in_pdl;
  for my $name (sort keys %{$in_capsules}) {
    my $cap = $in_capsules->{$name};
    my $nd  = PDL::ML::NDArray->from_dlpack($cap, backend => 'cpu');
    $in_pdl{$name} = $nd->to_pdl;
  }
  my $raw_out = $self->run(\%in_pdl);
  my %out_caps;
  for my $name (sort keys %{$raw_out}) {
    my $nd = PDL::ML::NDArray->from_pdl($raw_out->{$name}, device => 'cpu');
    $out_caps{$name} = $nd->to_dlpack(copy_on_readonly => 1, allow_bad => 0);
  }
  return \%out_caps;
}

sub _io_meta {
  my ($self) = @_;
  return $self->{_io_meta} if $self->{_io_meta};
  my $raw = _xs_io_info($self->{_ptr});
  my (@inputs, @outputs);
  for my $spec (@{ $raw->{inputs} // [] }) {
    push @inputs, {
      name       => $spec->{name},
      dims       => [ reverse @{ $spec->{dims} } ],
      trt_dims   => [ @{ $spec->{dims} } ],
      type       => _code_to_pdl_type($spec->{dtype_code}),
      dtype_code => $spec->{dtype_code},
    };
  }
  for my $spec (@{ $raw->{outputs} // [] }) {
    push @outputs, {
      name       => $spec->{name},
      dims       => [ reverse @{ $spec->{dims} } ],
      trt_dims   => [ @{ $spec->{dims} } ],
      type       => _code_to_pdl_type($spec->{dtype_code}),
      dtype_code => $spec->{dtype_code},
    };
  }
  $self->{_io_meta} = { inputs => \@inputs, outputs => \@outputs };
  return $self->{_io_meta};
}

sub inputs {
  my ($self) = @_;
  my $meta = $self->_io_meta;
  return [ map { { name => $_->{name}, dims => [ @{ $_->{dims} } ], type => $_->{type} } } @{ $meta->{inputs} } ];
}

sub outputs {
  my ($self) = @_;
  my $meta = $self->_io_meta;
  return [ map { { name => $_->{name}, dims => [ @{ $_->{dims} } ], type => $_->{type} } } @{ $meta->{outputs} } ];
}

sub tensor_names {
  my ($self) = @_;
  my $meta = $self->_io_meta;
  return [ map { $_->{name} } @{ $meta->{inputs} }, @{ $meta->{outputs} } ];
}

sub run {
  my ($self, $input, $out_nelem) = @_;
  if (ref($input) eq 'HASH') {
    my $meta   = $self->_io_meta;
    my @in_sp  = @{ $meta->{inputs} };
    my @out_sp = @{ $meta->{outputs} };
    my %known  = map { $_->{name} => 1 } @in_sp;
    for my $k (keys %$input) {
      croak "Unknown input '$k'" unless $known{$k};
    }

    my (@in_names, @in_bufs);
    for my $spec (@in_sp) {
      my $name = $spec->{name};
      croak "Missing required input '$name'" unless exists $input->{$name};
      my $pdl = $input->{$name};
      croak "Input '$name' must be a PDL ndarray"
        unless blessed($pdl) && $pdl->isa('PDL');
      my $typed = _convert_to_type($pdl, $spec->{type});
      my @trt_dims = reverse $typed->dims;
      my $has_dyn = grep { $_ < 0 } @{ $spec->{trt_dims} };
      _xs_set_input_shape($self->{_ptr}, $name, \@trt_dims) if $has_dyn;
      push @in_names, $name;
      push @in_bufs,  ${ $typed->get_dataref };
    }

    my (@out_names, @out_bytes, @out_pdl_dims, @out_types);
    for my $spec (@out_sp) {
      my $name = $spec->{name};
      my $trt_dims = _xs_exec_tensor_shape($self->{_ptr}, $name);
      my @pdl_dims = reverse @$trt_dims;
      my $nelem = 1;
      $nelem *= $_ for @pdl_dims;
      my $elem_sz = PDL::Core::howbig($spec->{type});
      push @out_names,    $name;
      push @out_bytes,    $nelem * $elem_sz;
      push @out_pdl_dims, \@pdl_dims;
      push @out_types,    $spec->{type};
    }

    my $raw_outs = _xs_run_named($self->{_ptr}, \@in_names, \@in_bufs, \@out_names, \@out_bytes);
    my %result;
    for my $i (0 .. $#out_names) {
      my @dims = @{ $out_pdl_dims[$i] };
      my $out  = @dims ? zeroes($out_types[$i], @dims) : zeroes($out_types[$i]);
      ${ $out->get_dataref } = $raw_outs->[$i];
      $out->upd_data;
      $result{ $out_names[$i] } = $out;
    }
    return \%result;
  }

  my $in_pdl = $input;
  croak 'out_nelem must be a positive integer'
    unless defined $out_nelem && $out_nelem =~ /\A[1-9]\d*\z/;
  my $in_f = float($in_pdl)->sever;
  my $raw  = _xs_run_f32($self->{_ptr}, ${ $in_f->get_dataref }, $in_f->nelem, $out_nelem);
  my $out  = zeroes(float, $out_nelem);
  ${ $out->get_dataref } = $raw;
  $out->upd_data;
  return $out;
}

sub predict {
  my ($self, $input, $out_buf) = @_;
  my $meta   = $self->_io_meta;
  my @in_sp  = @{ $meta->{inputs} };
  my @out_sp = @{ $meta->{outputs} };
  croak 'predict() requires a single-input model; use run(\%inputs) instead'
    if @in_sp != 1;
  my $res = $self->run({ $in_sp[0]{name} => $input });
  my @outs = map { $res->{ $_->{name} } } @out_sp;
  if (defined $out_buf && @outs == 1) {
    $out_buf .= $outs[0];
    $outs[0] = $out_buf;
  }
  return wantarray ? @outs : $outs[0];
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

sub CLONE_SKIP { 1 }

1;

__END__

=head1 NAME

PDL::ML::Engine::TensorRT - NVIDIA TensorRT GPU inference engine for PDL ndarrays

=head1 SYNOPSIS

    use PDL;
    use PDL::ML::Engine::TensorRT;

    my $eng = PDL::ML::Engine::TensorRT->load('model.engine');
    my $out = $eng->predict($input);

=head1 DESCRIPTION

Runs serialized TensorRT engines on ndarrays. An engine file only works with the
kind of GPU and the TensorRT version that it was built for.

PDL dimensions are in the reverse of the order that TensorRT uses, so an input of
shape (1, 3, 224, 224) is an ndarray of dimensions (224, 224, 3, 1).

=head1 METHODS

=head2 load

=for ref

Load an engine file onto a CUDA device.

=for usage

    my $eng = PDL::ML::Engine::TensorRT->load($path, device => 'cuda:1');

C<device> is C<auto> (the default), C<cuda>, or C<cuda:> and a number. The first
two mean C<cuda:0>. A number above 0 also makes that device the current one for
CUDA in this thread. For C<cuda:0> the current device is not changed, so the
engine is loaded onto whichever one is current.

Dies if the file cannot be loaded or there is no such device.

=head2 new

=for ref

Load an engine file onto the current CUDA device.

=for usage

    my $eng = PDL::ML::Engine::TensorRT->new(engine => $path);

C<engine> is required. Dies if the file cannot be loaded.

=head2 run

=for ref

Run the engine.

=for usage

    my $outputs = $eng->run({ $name => $input, ... });
    my $output  = $eng->run($input, $out_nelem);

The first form takes a hashref with an ndarray for every input, and returns a
hashref of output ndarrays by name. Inputs are converted to the type that the
engine needs. If an input has dimensions that are not fixed, they are set from
the ndarray. The size of an input whose dimensions are all fixed is not checked,
so make sure that it is right. Dies if an input is missing, unknown, or not an
ndarray, or if TensorRT reports an error.

The second form is for an engine whose first two tensors are an input and an
output of 32-bit floats with fixed dimensions. C<$out_nelem> is the number of
elements in the output, and is required. The input is converted to C<float>. The
result is a C<float> ndarray with one dimension. Dies if the number of elements in
the input or output is wrong.

=head2 predict

=for ref

Run an engine that has a single input.

=for usage

    my $output  = $eng->predict($input);
    my @outputs = $eng->predict($input);
    $eng->predict($input, $buffer);

Returns the first output in scalar context, and all outputs in the order of
L</outputs> in list context. If C<$buffer> is given and there is only one output,
the output is assigned to it, and it is returned. With several outputs the buffer
is ignored. Dies if the engine does not have exactly one input.

=head2 run_dlpack

=for ref

Run the engine on DLPack capsules.

=for usage

    my $capsules = $eng->run_dlpack({ $name => $capsule, ... });

Takes a hashref of DLPack capsules in CPU memory by input name, and returns a
hashref of capsules by output name, also in CPU memory. The engine is run with
L</run>. Needs L<PDL::ML::NDArray>. A second argument is accepted, but ignored.

=head2 inputs

=for ref

Describe the inputs of the engine.

=for usage

    for my $input (@{ $eng->inputs }) {
        print "$input->{name}: $input->{type} (@{ $input->{dims} })\n";
    }

Returns an arrayref of hashrefs with C<name>, C<dims> (an arrayref in PDL order),
and C<type> (a PDL type). A dimension that is not fixed is -1. Booleans are given
as C<byte>. Types that are not supported, such as 16-bit floats, are given as
C<float>, and cannot be used.

=head2 outputs

=for ref

Describe the outputs of the engine.

=for usage

    my $outputs = $eng->outputs;

Returns the same structure as L</inputs>.

=head2 tensor_names

=for ref

Return the names of the inputs, followed by those of the outputs.

=for usage

    my @names = @{ $eng->tensor_names };

Returns an arrayref.

=head2 device

=for ref

Return the name of the device that was asked for when the engine was loaded.

=for usage

    my $device = $eng->device;

For an object from L</new>, this is always C<cuda:0>.

=head2 available_devices

=for ref

List the kinds of device that can be used.

=for usage

    my @devices = PDL::ML::Engine::TensorRT->available_devices;

Always returns C<cuda>. It does not check that there is a GPU.

=head2 engine_name

=for ref

Return the name of this engine, C<tensorrt>.

=for usage

    my $name = PDL::ML::Engine::TensorRT->engine_name;

=head2 backend_version

=for ref

Return the version of this module.

=for usage

    my $version = PDL::ML::Engine::TensorRT->backend_version;

This is not the version of the TensorRT library.

=head2 integer_type

=for ref

Return the PDL type that this engine prefers for integers, C<long>.

=for usage

    my $type = PDL::ML::Engine::TensorRT->integer_type;

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
