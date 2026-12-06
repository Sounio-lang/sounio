#!/usr/bin/env bash
# Verify already signed LAB-001 fixtures with public keys only. OpenSSL is
# an external check on the Sig_structure output, not linked into either codec.
set -euo pipefail
fixture=$(realpath "${1:?loom-uneq-bridge-v1.json}")
sio=$(realpath "${2:?Madaros-built instrument}")
twin=$(realpath "${3:?C++23 twin}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
openssl version
for frame in request result; do
    role=owner
    if [[ $frame == result ]]; then role=lab; fi
    jq -er --arg k "${role}_public_key_hex" '.[$k]' "$fixture" > public.hex
    jq -er --arg k "${frame}_cose_hex" '.[$k]' "$fixture" |
        perl -ne 'chomp; print pack("H*",$_)' > frame.cbor
    "$sio" sign1 < frame.cbor > checked
    cmp checked frame.cbor
    "$twin" sign1 < frame.cbor > checked
    cmp checked frame.cbor
    perl - frame.cbor public.hex <<'PERL'
use strict;
use warnings;
use Digest::SHA qw(sha256);
sub load_file {open my $f,'<:raw',$_[0] or die $!; local $/; return <$f>;}
sub save_file {open my $f,'>:raw',$_[0] or die $!; print $f $_[1]; close $f or die $!;}
my $wire = load_file($ARGV[0]);
my $hex = load_file($ARGV[1]); chomp $hex;
die "unexpected public key" unless $hex =~ /^04[0-9a-f]{128}$/;
my $pub = pack('H*',$hex);
# Both instruments have checked the exact protected prefix and signature size.
my $protected = substr($wire,2,22);           # includes the bstr head
my $payload = substr($wire,25,-66);           # includes the bstr head
my $raw = substr($wire,-64);
die "key ID mismatch" unless substr($protected,-16) eq substr(sha256($pub),0,16);
my $aad = 'UNEQSELF/LOOM/BRIDGE/V1';
die "expected short AAD" unless length($aad) < 24;
save_file('fields',"\x83".$protected.chr(0x40+length($aad)).$aad.$payload);
save_file('public.der',pack('H*','3059301306072a8648ce3d020106082a8648ce3d030107034200').$pub);
sub integer {
    my $b = shift;
    $b =~ s/^\x00+(?=.)//s;
    $b = "\0".$b if ord(substr($b,0,1)) >= 128;
    return "\x02".chr(length($b)).$b;
}
my $parts = integer(substr($raw,0,32)).integer(substr($raw,32));
save_file('signature.der',"\x30".chr(length($parts)).$parts);
PERL
    "$sio" sig < fields > message
    "$twin" sig < fields > twin-message
    cmp message twin-message
    openssl dgst -sha256 -keyform DER -verify public.der -signature signature.der message
    # Flip one payload byte while preserving the canonical envelope and lengths.
    perl -0777 -pe 'substr($_,-1,1) = chr(ord(substr($_,-1,1)) ^ 1)' fields > changed
    "$sio" sig < changed > altered-message
    set +e
    openssl dgst -sha256 -keyform DER -verify public.der -signature signature.der altered-message > negative.log
    rc=$?
    set -e
    test "$rc" -eq 1
    grep -Fx 'Verification failure' negative.log
    echo "$frame: authentic verified, payload mutation refused"
    sha256sum message
done
