# Pool squared errors across distinct samples, including the transition.
BEGIN {FS=OFS=","}
NR==1 { next }
{
    k=$1 "," $2
    n[k]+=$4*$5
    for(j=5;j<=22;j++) a[k,j]+=$j
}
END {
    print "mode,length,streams,rollbacks,false_promotions,B1,A2,B3,C4,near_A,near_B,A_first,A_four,A_tail,B_first,B_four,B_tail,latent_plateau_rmse"
    for(k in n) {
        if(a[k,5]!=1012) exit 1
        printf "%s,%d,%d,%d",k,a[k,5],a[k,6],a[k,8]
        for(j=10;j<=15;j++) printf ",%d",a[k,j]
        for(j=16;j<=21;j++) {
            w=(j-16)%3
            printf ",%.7f",sqrt(a[k,j]/n[k]/(w==0?1:w==1?4:3))
        }
        split(k,b,",")
        if(b[2]) printf ",%.7f\n",sqrt(a[k,22]/n[k]/(2*b[2]))
        else print ",NA"
    }
}
