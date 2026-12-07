package PDL::ML::Engine::TensorRT;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use PDL::LiteF;
use XSLoader;

our $VERSION = '0.013';
XSLoader::load('PDL::ML::Engine::TensorRT', $VERSION);

sub new {
  my ($class, %args) = @_;
  croak 'engine => $path is required' unless defined $args{engine};
  my $ptr = _xs_load($args{engine});
  return bless { _ptr => $ptr, engine => $args{engine} }, $class;
}

sub run {
  my ($self, $input, $out_nelem) = @_;
  croak 'out_nelem must be a positive integer'
    unless defined $out_nelem && $out_nelem =~ /\A[1-9]\d*\z/;
  my $in_f = float($input)->sever;
  my $raw = _xs_run_f32($self->{_ptr}, ${ $in_f->get_dataref }, $in_f->nelem, $out_nelem);
  my $out = zeroes(float, $out_nelem);
  ${ $out->get_dataref } = $raw;
  $out->upd_data;
  return $out;
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

1;

__END__

=head1 NAME

PDL::ML::Engine::TensorRT - NVIDIA TensorRT GPU inference engine for PDL ndarrays

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
