#!/usr/bin/env perl
use strict;
use warnings;
use JSON::PP;
use File::Basename qw(basename);

# TSV: origin / case / CLI mode / expected ('=' roundtrip, '-' refuse,
# '?' exploratory, otherwise exact hex) / input hex. Bytes stay opaque.
my $root = shift or die "usage: corpus.pl protocol-directory\n";
my $state = 0xc1cb0526;
sub draw {
    $state ^= ($state << 13) & 0xffffffff;
    $state ^= $state >> 17;
    $state ^= ($state << 5) & 0xffffffff;
    return $state;
}
sub noise { return join '', map { sprintf '%02x', draw() & 255 } 1 .. $_[0]; }
sub row { print join("\t", @_), "\n" or die "write: $!"; }
sub head_hex {
    my ($kind, $n) = @_;
    my ($info, $extra) = $n < 24 ? ($n,'') :
        $n < 256 ? (24,pack('C',$n)) : $n < 65536 ? (25,pack('n',$n)) :
        $n < 4294967296 ? (26,pack('N',$n)) : (27,pack('Q>',$n));
    return unpack 'H*', pack('C', $kind * 32 + $info) . $extra;
}
sub bstr { head_hex(2,length($_[0])/2) . $_[0] }
sub generated { row('generated', @_); }

my $sample;
my @archive;
sub fields {
    my ($node, $path, $category, $file) = @_;
    if (ref $node eq 'HASH') {
        for my $k (sort keys %$node) {
            my $cat = $k eq 'canonical_hex' ? 'canonical' :
                $k =~ /(?:^|_)cose_hex$/ ? 'cose' :
                $k =~ /(?:^|_)cbor_hex$/ ? 'cbor' : $category;
            fields($node->{$k}, "$path/$k", $cat, $file);
        }
    } elsif (ref $node eq 'ARRAY') {
        for my $i (0 .. $#$node) { fields($node->[$i], "$path/$i", $category, $file); }
    } elsif ($category) {
        die "bad wire field $path" unless defined $node && $node =~ /\A(?:[0-9a-f]{2})+\z/;
        row($category, "$file$path", $category eq 'cose' ? 'sign1' : 'decode', '=', $node);
        push @archive, [$category."-archive", "$file$path", "archive", "=", $node] unless $category eq "cose";
    }
}

for my $f (sort glob "$root/vectors/*.json") {
    open my $fh, '<', $f or die "$f: $!";
    my $obj = decode_json(do {local $/; <$fh>});
    my $name = basename($f);
    fields($obj, '', '', $name);
    $sample = $obj->{request_cose_hex} if $name eq 'loom-uneq-bridge-v1.json';
}
die "missing signed request fixture" unless $sample;
for my $n (0,1,23,24,25,255,256,65535,65536,69627,69628) {
    my $s = noise($n);
    generated("bstr-$n",'decode',$n <= 69627 ? '=' : '-',bstr($s));
    generated("text-$n",'decode',$n <= 69627 ? '=' : '-',head_hex(3,$n).'41'x$n);
}
for my $major (0,1) {
    for my $wire (qw(00 17 1818 18ff 190100 19ffff 1a00010000 1affffffff
                     1b0000000100000000 1b7fffffffffffffff 1b8000000000000000 1bffffffffffffffff)) {
        my $hex = sprintf('%02x', $major*32 + hex(substr($wire,0,2))) . substr($wire,2);
        generated("integer-$hex",'decode','=',$hex);
    }
}
for my $k (0..6) {
    for my $h (qw(1805 190018 1a00000100 1b0000000000010000 1c 1d 1e 1f)) {
        my $lead = sprintf '%02x', $k * 32 + hex(substr($h,0,2));
        generated("bad-head-$k-$h",'decode','-', $lead . substr($h,2) . ($h eq '1f' ? 'ff' : ''));
    }
}
for my $k (2..5) {
    for my $size (qw(0000000100000000 8000000000000000 ffffffffffffffff)) {
        generated("impossible-length-$k-$size",'decode','-',sprintf('%02x',$k*32+27).$size);
    }
}
for my $case (
    ['lexical','a21818002000','='], ['length-first','a22000181800','-'],
    ['nested-keys','a2810000810100','='], ['duplicate-arrays','a2810000810001','-'],
    ['duplicate-maps','a2a1000100a1000101','-'], ['utf8','6af0908080ed9fbfe0a080','='],
    (map {["utf8-$_",head_hex(3,length($_)/2).$_,'-']} qw(c080 c1bf c2 e08080 eda080 f0808080 f4908080 80 f5808080)),
    ['deep','81'x69631 .'00','='], ['deep-truncated','81'x69632,'-'],
    ['wide','9a00010000'.'00'x65536,'='], ['tag-scalar','d212','='],
    ['empty','','-'], ['empty-map','a0','='], ['false','f4','='], ['null','f6','='],
    ['indef-array','9f01ff','-'], ['indef-map','bf0000ff','-'],
    ['indef-bstr','5f4100ff','-'], ['indef-tstr','7f6161ff','-'],
    ['8byte-top-tag','db000000010000000000','-']
) { generated($case->[0], 'decode', $case->[2], $case->[1]); }

for my $i (0..179) {
    my $v = head_hex($i % 2, draw());
    my $bytes = bstr(noise(draw() % 100));
    my $array = '82'.$v.$bytes;
    my $key = head_hex(0,draw()%23);
    my $map = 'a2'.$key.$array.'20'.$v;
    generated("valid-$i",'decode','=',$map);
    my @bad = ('18'.$key, '9f'.$array.'ff', 'bf'.$key.$array.'ff', '5f'.$bytes.'ff',
               '7f6141ff','a2'.$key.$array.$key.$v,'a220'.$v.$key.$array,$map.'00',
               substr($map,0,-2),sprintf('%02x',28+$i%3), 'd3'.$array);
    generated("mutation-$i",'decode','-',$bad[$i % @bad]);
    generated("random-$i",'decode','?',noise(draw()%65));
}

my $context = '846a5369676e617475726531';
for my $i (0..47) {
    my $p = bstr(noise($i));
    my $a = bstr(noise(draw()%35));
    my $b = bstr(noise($i == 47 ? 65536 : draw()%285));
    generated("sig-$i",'sig',$context.$p.$a.$b, '83'.$p.$a.$b);
}
for my $test (['8340404100',$context.'40404100'],['83404040',$context.'404040'],
              ['83404040ff','-'],['8340580000','-'],['834040','-'],
              ['83404000','-'],['8440404040','-'],['9803404040','-']) {
    generated("sig-probe-$test->[0]",'sig',$test->[1],$test->[0]);
}
my $header = substr($sample,6,42);
my $existing_sig = substr($sample,-128);
die "unexpected fixture shape" unless $header =~ /^a201260450/;
my $env = sub { 'd284'.bstr($_[0]).$_[1].$_[2].bstr($_[3]) };
generated('sign1-positive','sign1','=',$env->($header,'a0','40',$existing_sig));
for my $n (69632,69633) {
    my $overhead = length($env->($header,'a0','5a00000000',$existing_sig))/2;
    generated("signed-size-$n",'sign1',$n == 69632 ? '=' : '-',
              $env->($header,'a0',bstr('00' x ($n-$overhead)),$existing_sig));
}
for my $case (['alg','a201270450'.substr($header,10),'a0','40',$existing_sig],
              ['kid','a20126044f'.substr($header,10,30),'a0','40',$existing_sig],
              ['protected-order','a20450'.substr($header,10).'0126','a0','40',$existing_sig],
              ['protected-trailing',$header.'00','a0','40',$existing_sig],
              ['map',$header,'a10126','40',$existing_sig], ['payload',$header,'a0','f6',$existing_sig],
              ['signature',$header,'a0','40',substr($existing_sig,2)]) {
    my ($label,@parts) = @$case;
    generated("sign1-$label",'sign1','-',$env->(@parts));
}

# Archive compatibility and non-minimal-head controls from the original run.
row(@$_) for @archive;
for my $hex (qw(f3 f4 f5 f6 f7 f814 f815 f816 f818 f90000 fb0000000000000000 ff)) {
    generated("archive-$hex", 'archive', $hex =~ /^f[456]$/ ? '=' : '-', $hex);
    generated("strict-$hex", 'decode', $hex =~ /^f[456]$/ ? '=' : '-', $hex);
}
for my $kind (2..5) {
    # Supply all contents: a failure must not be attributable to truncation.
    for my $n (1,24,256) {
        my $width = $n == 1 ? 1 : $n == 24 ? 2 : 4;
        my $info = $width == 1 ? 24 : $width == 2 ? 25 : 26;
        my $bad_head = sprintf('%02x%0*x',$kind*32+$info,2*$width,$n);
        my $body = $kind == 3 ? '61'x$n : $kind == 5 ?
                   join('', map {head_hex(0,$_).'00'} 0..$n-1) : '00'x$n;
        generated("minimal-control-$kind-$n",'decode','=',head_hex($kind,$n).$body);
        generated("overlong-$kind-$n",'decode','-',$bad_head.$body);
    }
}

# Founder amendment. Keep the previous wire inputs in place, then exercise
# every immediate simple value and every possible one-byte simple argument.
for my $info (0..23) {
    my $byte = sprintf '%02x', 0xe0 + $info;
    generated("amended-simple-$info", 'decode', $info >= 20 && $info <= 22 ? '=' : '-', $byte);
}
for my $arg (0..255) {
    generated("amended-next-byte-$arg", 'decode', '-', sprintf('f8%02x', $arg));
}
for my $bad (qw(f9 fa fb fc fd fe ff f93c00 f97c00 f97e00 fa3f800000 fa7fc00000
                fb3ff0000000000000 fb7ff8000000000000 f90014 fa00000015 fb0000000000000016)) {
    generated("amended-nested-invalid-$bad", 'decode', '-', '82f4'.$bad);
}
for my $case (
    ['array','83f4f5f6','='], ['map','a3f4f5f5f6f6f4','='],
    ['tagged','d281f6','='], ['duplicate','a2f400f401','-'],
    ['unordered','a2f500f400','-'], ['trailing','f4f5','-'],
    ['opaque','44f7f8ffff','='], ['undefined-in-map','a1f4f7','-']
) { generated("amended-$case->[0]", 'decode', $case->[2], $case->[1]); }

# A2. Include the four original disagreements and test keys, values, and
# deeper containers. Byte strings remain opaque even when they contain d2.
for my $case (
    ['array',              '81d200',       '-'],
    ['map-value',          'a100d200',     '-'],
    ['tag-in-tag',         'd2d200',       '-'],
    ['tag-array',          'd281d200',     '-'],
    ['map-key',            'a1d200f6',     '-'],
    ['map-value-array',    'a10081d2f5',   '-'],
    ['tag-map-value',      'd2a100d2f6',   '-'],
    ['later-array-item',   '8200d280',     '-'],
    ['root-tag-map',       'd2a100f6',     '='],
    ['root-tag-bytes',     'd242d200',     '='],
    ['map-opaque-value',   'a10042d200',   '=']
) { generated("a2-$case->[0]", 'decode', $case->[2], $case->[1]); }
