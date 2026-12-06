#!/usr/bin/env perl
# Run in job-private scratch containing {codex,agy,vectors}.tsv and build/.
# Each invocation gets a fresh process, so one failing input cannot mask later cases.
use strict;
use warnings;
use Digest::SHA qw(sha256_hex);
use IO::Handle;

my ($out) = @ARGV;
die "usage: cross-check.pl evidence-directory\n" unless defined $out;
my @bins = qw(codex-sio codex-cpp agy-sio agy-cpp);
sub report {
    my ($name,@headers) = @_;
    open my $f, '>', "$out/$name" or die $!;
    print $f join("\t",@headers),"\n";
    return $f;
}
my $results = report('results.tsv', qw(group case input_sha256), @bins, qw(unanimous exact));
my $anomalies = report('anomalies.tsv', qw(group case input_hex), @bins);
$anomalies->autoflush(1);
my %seen;
my %counts;

sub execute {
    my ($bin,$input,@args) = @_;
    open my $f, '>:raw','in.bin' or die $!;
    print $f $input;
    close $f or die $!;
    my $pid = fork();
    die $! unless defined $pid;
    if (!$pid) {
        open STDIN, '<:raw', 'in.bin' or die $!;
        open STDOUT, '>:raw','out.bin' or die $!;
        alarm(60);
        exec {"build/$bin"} "build/$bin", @args;
        die "exec $bin: $!";
    }
    waitpid($pid,0) == $pid or die $!;
    my $status = $?;
    open my $raw, '<:raw', 'out.bin' or die $!;
    my $bytes = do {local $/; <$raw>} // '';
    return ($status & 127 ? 'SIGNAL-'.($status & 127) : 'EXIT-'.($status >> 8), $bytes);
}

sub outcome {
    my ($bin,$hex,$sig) = @_;
    if ($bin =~ /^codex/) {
        my ($rc,$raw) = execute($bin,pack('H*',$hex),$sig ? ('sig') : ());
        return ('A',unpack('H*',$raw)) if $rc eq 'EXIT-0';
        return ('R','') if $rc eq 'EXIT-1' && $raw eq '';
        return ($rc,unpack('H*',$raw));
    }
    my $line = $sig ? join("\t",'SIG','x',@$sig) : "CBOR\tx\tstrict\t$hex";
    my ($rc,$raw) = execute($bin,"$line\n");
    return ($rc,unpack('H*',$raw)) unless $rc eq 'EXIT-0';
    return ('R','') if $raw eq ($sig ? "SIG\tx\tREJECT\n" : "CBOR\tx\tREJECT\n");
    return ('A',$1) if !$sig && $raw =~ /\ACBOR\tx\tACCEPT\t((?:[\da-f]{2})*)\n\z/;
    if ($sig && $raw =~ /\ASIG\tx\tOK\t([\da-f]{64})\t((?:[\da-f]{2})*)\n\z/) {
        my ($digest,$bytes) = ($1,$2);
        return ('A',$bytes) if $digest eq sha256_hex(pack('H*',$bytes));
    }
    return ('BAD-REPLY',unpack('H*',$raw));
}

sub tally {
    my ($group,$outcomes,$agree,$exact) = @_;
    my $c = $counts{$group} //= {};
    ++$c->{rows};
    for my $i (0..3) { ++$c->{"$i:".$outcomes->[$i][0]}; }
    ++$c->{agree} if $agree;
    ++$c->{exact} if $exact;
}

sub compare_case {
    my ($group,$id,$hex,$sig) = @_;
    die "bad hex $group/$id" unless $hex =~ /\A(?:[\da-f]{2})*\z/;
    my @obs = map { [outcome($_,$hex,$sig)] } @bins;
    my %distinct = map { join(':',@$_) => 1 } @obs;
    my $normal = !grep { $_->[0] ne 'A' && $_->[0] ne 'R' } @obs;
    my $agree = $normal && keys(%distinct) == 1;
    my $want = $sig ? '846a5369676e617475726531'.substr($hex,2) : $hex;
    my $exact = !grep { $_->[0] ne 'A' || $_->[1] ne $want } @obs;
    if (!$agree || grep { $_->[0] eq 'A' && $_->[1] ne $want } @obs) {
        print $anomalies join("\t",$group,$id,$hex,map { join(':',@$_) } @obs),"\n" or die $!;
    }
    print $results join("\t", $group,$id,sha256_hex(pack('H*',$hex)),
        (map { $_->[0].':'.sha256_hex(pack('H*',$_->[1])) } @obs),
        $agree ? 'yes' : 'no', $exact ? 'yes' : 'no'),"\n";
    tally($group,\@obs,$agree,$exact);
    if (!$sig) {
        # Re-test duplicate occurrences and detect order/process-dependent outcomes.
        my $key = join('|',map { join(':',@$_) } @obs);
        if (exists $seen{$hex}) {
            die "inconsistent repeat $group/$id" if $seen{$hex} ne $key;
        } else {
            $seen{$hex} = $key;
            tally('unique-strict',\@obs,$agree,$exact);
        }
    }
}

sub bstr {
    my $n = length($_[0])/2;
    my $head = $n < 24 ? pack('C',64+$n) : $n <= 255 ? pack('CC',88,$n) :
               $n <= 65535 ? pack('Cn',89,$n) : pack('CN',90,$n);
    return unpack('H*',$head).$_[0];
}
for my $file (qw(vectors codex agy)) {
    open my $rows,'<',"$file.tsv" or die $!;
    while (<$rows>) {
        chomp;
        my @f = split /\t/,$_, -1;
        if ($file eq 'codex') {
            compare_case($file,"$f[0]/$f[1]",$f[4]);
        } elsif ($f[0] eq 'CBOR') {
            compare_case($file,$f[1],$f[3]);
        } elsif ($file eq 'agy' && $f[0] eq 'SIG') {
            my @fields = @f[2..4];
            my $transport = '83'.join('',map { bstr($_) } @fields);
            compare_case($file,$f[1],$transport);
            compare_case('sig-operation',$f[1],$transport,\@fields);
        } else { die "unrecognized $file record"; }
    }
}
my $summary = report('summary.tsv',qw(group rows), (map { ("$_-A","$_-R","$_-error") } @bins),
                     qw(unanimous exact-accepts));
for my $group (qw(vectors codex agy unique-strict sig-operation)) {
    my $c = $counts{$group};
    my @cells;
    for my $i (0..3) {
        my $a = $c->{"$i:A"} // 0;
        my $r = $c->{"$i:R"} // 0;
        push @cells,$a,$r,$c->{rows}-$a-$r;
    }
    print $summary join("\t",$group,$c->{rows},@cells,$c->{agree}//0,$c->{exact}//0),"\n";
}
close $_ or die $! for $summary,$anomalies,$results;
