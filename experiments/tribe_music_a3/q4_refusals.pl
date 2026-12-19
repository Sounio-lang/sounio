# Minimal run-1 fixture used by the Slurm unit checks. Vertex 0 alone
# represents parcel 1, so making its raw series constant empties the parcel.
use strict;
use warnings;
use File::Path qw(make_path);
use MIME::Base64 qw(encode_base64);
use Compress::Zlib qw(compress);
my ($root,$case)=@ARGV;
die "unknown case" unless $case =~ /^(empty|nr|nonfinite|finite)$/;
sub save {
    my ($path,$data)=@_;
    open my $out, '>:raw', $path or die "$path: $!";
    print {$out} $data or die $!;
    close $out or die $!;
}
my $atlas="$root/data/schaefer2018-200-fsaverage5";
my $pred="$root/a3-q1/preds";
my $func="$root/derivatives/fmriprep-25.2.8/sub-001/func";
make_path($atlas,$pred,$func);
my $annot=pack('N',100);
for my $v (0..99) {$annot.=pack('N2',$v,$v+1)}
$annot.=pack('N5',1,-2,101,0,100);
my @nets=qw(Vis SomMot DorsAttn SalVentAttn Limbic Cont Default);
for my $p (1..100) {
    my $name="7Networks_".$nets[$p%7]."_P$p\0";
    $annot.=pack('N2',$p,length $name).$name.pack('N4',$p,0,0,0);
}
for my $side (qw(lh rh)) {save("$atlas/$side.Schaefer2018_200Parcels_7Networks_order.annot",$annot)}
for my $r (1..6) {save(sprintf("$pred/true-run-%02d.f32",$r),"\0" x (200*615*4))}
my @motion=qw(trans_x trans_y trans_z rot_x rot_y rot_z);
my @names=(qw(white_matter csf),reverse(@motion),map {$_.'_derivative1'} @motion);
my $tsv=join("\t",@names)."\n";
my $gii='<GIFTI Version="1.0" NumberOfDataArrays="410">';
for my $t (0..409) {
    $tsv.=join("\t",map { $_ eq 'trans_x' ? ($t%3) : 'n/a' } @names)."\n";
    my @data=map { (($t+$_)%7) } 0..99;
    $data[0]=$case eq 'empty' ? 3 : $t%3;
    my $bytes=pack('f<*',@data);
    substr($bytes,0,4,pack('V',0x7fc00000)) if $case eq 'nonfinite' && $t==409;
    $gii.='<DataArray Intent="NIFTI_INTENT_TIME_SERIES" DataType="NIFTI_TYPE_FLOAT32" ArrayIndexingOrder="RowMajorOrder" Dimensionality="1" Encoding="GZipBase64Binary" Endian="LittleEndian" Dim0="100"><Data>'.encode_base64(compress($bytes),'').'</Data></DataArray>';
}
my $stem="$func/sub-001_task-Test_run-01";
save("${stem}_desc-confounds_timeseries.tsv",$tsv);
for my $side (qw(L R)) {
    my $h="${stem}_hemi-${side}_space-fsaverage5_bold";
    save("$h.func.gii",$gii.'</GIFTI>');
    save("$h.json",'{"RepetitionTime":1.5,"StartTime":0.709}');
}
# Finite two-hemisphere fixture. Only input-writing uses Perl. Every quantity
# including the paired SEs is computed by the same Sounio analysis functions.
if ($case eq 'finite') {
    for my $r (1..6) {
        my $raw=join('',map {
            my $v=$_;
            pack('f<*',map {sin(0.031*($_+$r)*($v%11+1))+cos(0.027*$_*($v%7+1)+$r)} 0..614)
        } 0..199);
        save(sprintf("$pred/true-run-%02d.f32",$r),$raw);
    }
    srand(12);
    for my $s (1..5) {
        my $subject=sprintf("sub-%03d",$s);
        my $dir="$root/derivatives/fmriprep-25.2.8/$subject/func";
        make_path($dir);
        for my $r (1..6) {
            my $base=sprintf("%s/%s_task-Test_run-%02d",$dir,$subject,$r);
            save("${base}_desc-confounds_timeseries.tsv",$tsv);
            for my $side (qw(L R)) {
                my $h="${base}_hemi-${side}_space-fsaverage5_bold";
                my $xml='<GIFTI Version="1.0" NumberOfDataArrays="410">';
                for my $t (0..409) {
                    my @vals=map {
                        my $p=$_+($side eq 'R' ? 100 : 0);
                        rand()+0.7*sin(($t+$r)*0.09*($p%4+1))+0.4*cos(($t+$r)*0.11*(($p+$s)%9+1))
                    } 1..100;
                    $xml.='<DataArray Intent="NIFTI_INTENT_TIME_SERIES" DataType="NIFTI_TYPE_FLOAT32" ArrayIndexingOrder="RowMajorOrder" Dimensionality="1" Encoding="GZipBase64Binary" Endian="LittleEndian" Dim0="100"><Data>'.encode_base64(compress(pack('f<*',@vals)),'').'</Data></DataArray>';
                }
                save("$h.func.gii",$xml.'</GIFTI>');
                save("$h.json",'{"RepetitionTime":1.5,"StartTime":0.709}');
            }
        }
    }
}
