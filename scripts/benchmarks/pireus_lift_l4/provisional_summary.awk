# Aggregate unique plateau streams. Window 1 starts just after the last-sample return.
BEGIN {
    FS=","
    print "mode,length,streams,session_changed,overlay_used,near_1,near_4,exact_1,exact_ever,final_exact,output_near_1,first_rmse,first_four_rmse,next_twelve_rmse,observed_rmse,latent_rmse"
}
NR>1 && $2=="plateau" {
    k=$1 "," $7
    n[k]++; change[k]+=($8>0); used[k]+=($9>0)
    near[k]+=($11==1); four[k]+=($11==4)
    exact[k]+=($12==1); ever[k]+=($12>0); final[k]+=($19==0)
    fast[k]+=($13==1)
    first[k]+=$14; early[k]+=$15; late[k]+=$16
    obs[k]+=$17; truth[k]+=$18
    size[k]+=$4; samples[k]+=($7+1)*$4
}
END {
    for(k in n) printf "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f,%.7f\n",
        k,n[k],change[k],used[k],near[k],four[k],exact[k],ever[k],final[k],fast[k],
        sqrt(first[k]/size[k]),sqrt(early[k]/(4*size[k])),sqrt(late[k]/(12*size[k])),
        sqrt(obs[k]/samples[k]),sqrt(truth[k]/samples[k])
}
