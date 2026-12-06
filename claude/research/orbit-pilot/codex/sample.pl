use strict;
use warnings;
use Digest::SHA qw(sha256_hex);
my $seed = '20261205';
my %rank;
for my $path (glob 'tests/run-pass/*.sio') {
    open my $fh, '<', $path or die "$path: $!";
    local $/;
    my $src = <$fh>;
    my @head = (split /\n/, $src)[0..7];
    next if grep { defined && m{^//@\s*ignore\b} } @head;
    next unless $src =~ /^\s*(?:pub\s+)?fn\s+main\s*\(/m;
    $rank{$path} = sha256_hex("$seed\0$path");
}
my @ordered = sort { $rank{$a} cmp $rank{$b} || $a cmp $b } keys %rank;
die "insufficient corpus" if @ordered < 200;
print "$_\n" for @ordered[0..199];
