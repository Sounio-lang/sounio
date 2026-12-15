# Aggregate distinct streams. Use -v split_by=amp, noise, len, steps or noise_amp.
BEGIN {
    FS=","
    print "gate,scene,group,streams,onset_rejects,later_rejects,all_rejects,exposed_rejects,exposed_windows,transferred,first_at_68,ema_mae,observed_rmse,latent_rmse,following_latent_rmse,step_65_68_rmse"
}
NR>1 {
    group="all"
    if(split_by=="noise") group=$3
    if(split_by=="steps") group=$4
    if(split_by=="amp") group=$6
    if(split_by=="len") group=$7
    if(split_by=="noise_amp") group=$3 "x_" $6
    k=$1 "," $2 "," group
    n[k]++; onset[k]+=$8; later[k]+=$9; rejected[k]+=$11
    hit[k]+=$10; exposed[k]+=$7; moved[k]+=($12>0); ready[k]+=($13==68)
    drift[k]+=$14; observed[k]+=$16; latent[k]+=$17; count[k]+=($7+1)*$4
    following[k]+=$18; follow_n[k]+=$4*$7; initial[k]+=$19; initial_n[k]+=4*$4
}
END {
    for(k in n) printf "%s,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
        k,n[k],onset[k],later[k],rejected[k],hit[k],exposed[k],moved[k],ready[k],
        drift[k]/exposed[k]/256,sqrt(observed[k]/count[k]),sqrt(latent[k]/count[k]),
        sqrt(following[k]/follow_n[k]),sqrt(initial[k]/initial_n[k])
}
