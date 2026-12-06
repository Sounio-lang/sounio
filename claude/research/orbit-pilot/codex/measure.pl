# Static source measurement, from repository root. Run sample.pl first.
use strict;
use warnings;
use File::Basename qw(dirname);
use File::Spec;
use FindBin;
my $out="$FindBin::Bin/evidence";
my (%imports,%matches,%algebras,%unresolved);
sub resolve_path {
    my ($base,$name)=@_;
    my @parts=split m{/},$name;
    my $pkg=shift @parts; $pkg=~tr/_/-/;
    my $pkgpath="packages/$pkg/src/".(@parts?join('/',@parts):'lib');
    my @roots;
    for(my $dir=$base;$dir ne '.';$dir=dirname($dir)){push @roots,$dir}
    my @try=(map {"$_/$name.sio"} @roots);
    push @try,"$name.sio","stdlib/$name.sio","self-hosted/$name.sio","$pkgpath.sio";
    push @try,"$base/$name/mod.sio" if $name!~m{/};
    push @try,"$name/mod.sio","stdlib/$name/mod.sio","stdlib/$name/lib.sio","self-hosted/$name/mod.sio","$pkgpath/mod.sio";
    for(@try){return File::Spec->canonpath($_) if -f}
    return;
}
sub scan {
    my ($path)=@_;
    return if exists $imports{$path};
    open my $f,'<',$path or die "$path: $!";
    local $/; my $src=<$f>; $imports{$path}=[];
    # Tokens retain literal spelling. Discard comments before matching identifiers.
    my @t;
    while($src=~m{(//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[A-Za-z_][A-Za-z0-9_]*|\d[\w]*|::|[^\s])}gs){
        my $x=$1; next if $x=~m{^//|^/\*}; push @t,$x;
    }
    my ($depth,$name,$body,$pending)=(0,'',-1,'');
    for(my $i=0;$i<@t;++$i){
        my $x=$t[$i];
        if($x eq 'use' && $depth==0){
            my $j=$i+1; my @p;
            while($j<@t && $t[$j]=~/^\w+$/){push @p,$t[$j++];last unless $t[$j] eq '::';++$j}
            my $dir=dirname($path);
            while(@p && $p[0] eq 'super'){shift @p;$dir=dirname($dir)}
            my $n=join('/',@p);
            my $dep=resolve_path($dir,$n);
            if(!$dep && @p>1){pop @p;$dep=resolve_path($dir,join('/',@p))}
            if($dep){push @{$imports{$path}},$dep}else{$unresolved{"$path $n"}=1}
        }
        if($x eq 'fn' && ($t[$i+1]//'')=~/^\w+$/){$pending=$t[$i+1]}
        if($x eq '{'){++$depth;if($pending ne ''){$name=$pending;$body=$depth;$pending=''}}
        if($x eq '}'){if($depth==$body){$name='';$body=-1}--$depth}
        # Candidates for the checked octonion multiply, inspected individually.
        $algebras{$path}=1 if $x eq 'algebra' && ($t[$i+1]//'')=~/^O\w{7}$/;
        $algebras{$path}=1 if $x eq "Hyper" && ($t[$i+1]//"") eq "<";
        my $arm=0;
        $arm=2 if $x eq '~';
        $arm=3 if $x eq '"/tmp/sounio_version.json"';
        if($x eq '(' && ($t[$i+1]//'') eq 'nc' && ($t[$i+2]//'') eq ','
           && ($t[$i+3]//'')=~/^0*4_*5(?:[iu]\d+)?$/){$arm=4}
        $matches{$path}{$arm}{$name||'<global>'}=1 if $arm;
    }
    if (grep {/^f128$/} @t) {
        push @{$imports{$path}}, grep {-f} qw(stdlib/math/softfloat_f128.sio stdlib/math/softfloat_f128_fmt.sio);
    }
}
sub closure {
    my($entry)=@_;my @queue=($entry);my %seen;
    while(@queue){my $p=pop @queue;next if $seen{$p}++;scan($p);push @queue,@{$imports{$p}}}
    return sort keys %seen;
}
open my $list,'<',"$FindBin::Bin/corpus.txt" or die;
chomp(my @corpus=<$list>);
my @main=closure('self-hosted/compiler/main.sio');
open my $mods,'>',"$out/main-modules.txt" or die; print $mods "$_\n" for @main;
open my $cand,'>',"$out/octonion-candidates.tsv" or die;
open my $deps,'>',"$out/corpus-trigger-evidence.tsv" or die;
my (%ts,%tc);
for my $entry ('self-hosted/compiler/main.sio',@corpus){
    for my $p (closure($entry)){
        print $cand "$entry\t$p\n" if $algebras{$p};
        if ($algebras{$p} && $p ne "tests/run-pass/algebra_properties_basic.sio" && $p ne "stdlib/algebra/octonion.sio"){die "Review octonion operations in $p before accepting the empty op set"}
        for my $arm(2..4){
            for my $fn(sort keys %{$matches{$p}{$arm}}){
                if ($entry eq 'self-hosted/compiler/main.sio'){$ts{$arm}{"$p $fn"}=1}
                else{$tc{$arm}{$entry}=1;print $deps "M$arm\t$entry\t$p\t$fn\n"}
            }
        }
    }
}
for my $arm(1..4){
    for my $kind(qw(T_S E T_C)){
        my @s=$kind eq 'T_S' ? sort keys %{$ts{$arm}} : $kind eq 'T_C' ? sort keys %{$tc{$arm}} :
            $arm==4 ? grep {/ emit_builtin_print_int_into$/} sort keys %{$ts{$arm}} : ();
        open my $file,'>',"$out/M$arm.$kind" or die; print $file "$_\n" for @s;
    }
}
open my $u,'>',"$out/unresolved-imports.txt" or die; print $u "$_\n" for sort keys %unresolved;
