#!/usr/bin/env perl
use strict;
use warnings;
use Digest::SHA qw(sha256_hex);

my ($corpus,$sio,$twin,$resultdir) = @ARGV;
die "usage: compare.pl CORPUS SIO TWIN RESULTDIR" unless $resultdir;
open my $rows, '<', $corpus or die $!;
open my $report, '>', "$resultdir/results.tsv" or die $!;
open my $anomaly, '>>', "$resultdir/disagreements.tsv" or die $!;
$anomaly->autoflush(1);
print $report "origin\tid\tmode\tinput_sha256\tsio_status\ttwin_status\tsio_output_sha256\ttwin_output_sha256\tequal\texpected\tfirst_simple_offset_hex\n";
my (%counts, %seen);
my ($diff,$failed) = (0,0);

sub run {
    my ($bin,$mode) = @_;
    my $pid = fork();
    die "fork: $!" unless defined $pid;
    if (!$pid) {
        open STDIN, '<:raw', 'input.bin' or die $!;
        open STDOUT, '>:raw', 'output.bin' or die $!;
        exec {$bin} $bin, ($mode eq 'decode' ? () : $mode);
        die "exec $bin: $!";
    }
    waitpid($pid,0) == $pid or die $!;
    my $status = $?;
    open my $out, '<:raw', 'output.bin' or die $!;
    return (($status & 127) ? 'signal-'.($status & 127) : $status >> 8,
            do {local $/; <$out>} // '');
}

# Diagnostic for archive fixtures: walk CBOR heads without entering strings.
# Report the first actual major-7 item, never a byte found in a string body.
sub first_simple {
    my ($s) = @_;
    my $i = 0;
    while ($i < length($s)) {
        my $pos = $i;
        my $lead = ord substr($s,$i++,1);
        my ($k,$n) = (int($lead/32),$lead%32);
        return sprintf('%d:%02x',$pos,$lead) if $k == 7;
        return '' if $n > 27;
        if ($n >= 24) {
            my $width = 1 << ($n - 24);
            return '' if $width > length($s)-$i;
            $n = unpack((qw(C n N Q>))[($n-24)],substr($s,$i,$width));
            $i += $width;
        }
        $i += $n if $k == 2 || $k == 3;
    }
    return '';
}
while (<$rows>) {
    chomp;
    my ($origin,$id,$mode,$expect,$hex) = split /\t/,$_, -1;
    die "duplicate case $origin:$id" if $seen{"$origin:$id"}++;
    my $input = pack 'H*',$hex;
    open my $fh, '>:raw', 'input.bin' or die $!;
    print $fh $input;
    close $fh or die $!;
    my ($a,$x) = run($sio,$mode);
    my ($b,$y) = run($twin,$mode);
    my $equal = $a eq $b && $x eq $y;
    if (!$equal) {
        # Persist complete input and both outputs BEFORE classification.
        print $anomaly join("\t",$origin,$id,$mode,$hex,$a,unpack('H*',$x),$b,unpack('H*',$y)),"\n";
        ++$diff;
    }
    my $clean = ($a eq '0' || ($a eq '1' && $x eq '')) &&
                ($b eq '0' || ($b eq '1' && $y eq ''));
    my $want = $expect eq '=' ? $input : ($expect =~ /\A[0-9a-f]+\z/ ? pack('H*',$expect) : '');
    my $ok = $clean && $equal && ($expect eq '?' ||
             ($expect eq '-' ? $a eq '1' : $a eq '0' && $x eq $want));
    my $simple = ($origin eq "canonical" || $origin eq "cbor") ? first_simple($input) : "";
    ++$failed unless $ok;
    my $kind = $a eq '0' ? 'accept' : $a eq '1' ? 'refuse' : 'abnormal';
    ++$counts{"$origin\t$kind"};
    print $report join("\t", $origin,$id,$mode,sha256_hex($input),$a,$b,sha256_hex($x),sha256_hex($y),
        $equal ? 'yes' : 'no', $ok ? 'pass' : 'miss', $a eq "1" ? $simple : ""),"\n";
}
close $report or die $!;
print "$_\t$counts{$_}\n" for sort keys %counts;
print "disagreements=$diff unexpected_or_process_failures=$failed signatures_created=0\n";
exit($diff || $failed ? 1 : 0);
