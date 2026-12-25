# Invoke with Q4's lane S reference and the synthetic Q5 table in that order.
BEGIN {
    FS="\t"; split("P5 P4 NR5",vs," "); split("AUD AUDR AUDQ",rs," ")
    split("E0 ET N1 N2 N3 N4 N5 L1 L LN1 LN2 LN3 LN4 LN5 LT LTN1 LTN2 LTN3 LTN4 LTN5 ETo No1 No2 No3 No4 No5 ETa Na1 Na2 Na3 Na4 Na5",es," ")
    split("idiff iself iothers p acc se",qs," ")
    for(i in vs) {
        v=vs[i]; n=(v=="P4"?4:5)
        for(j in rs) {
            r=rs[j]
            for(k in es) {
                for(l in qs) if(v!="NR5" || qs[l]!="se") expected[v,r,es[k]"."qs[l]]=1
                if(r=="AUD") for(t=1;t<=n;t++) expected[v,r,es[k]".d."t]=1
            }
            for(t=1;t<=9;t++) contrast("H"t)
            if(r=="AUD"){contrast("D6");contrast("D7")}
        }
    }
    for(t=1;t<=200;t++) if(t!=15 && t!=16 && t!=44 && t!=116 && t!=117){
        r=sprintf("P%03d",t);expected["P5",r,"c"]=expected["P5",r,"inR"]=1
    }
}
function contrast(q){expected[v,r,q]=1;if(v!="NR5")expected[v,r,q".se"]=1}
FNR==1 {if($0!="variant\tregion\tquantity\tvalue")bad++;next}
NR==FNR {
    if($2=="AUD" && ($3~/^(ET|E0|N[1-5])\.(acc|se|p|iself|iothers|idiff|d\.[1-5])$/ || $3~/^G3(\.se)?$/)){
        sub(/^G3/,"H6",$3);ref[$1,$2,$3]=$4
    };next
}
{
    key=$1 SUBSEP $2 SUBSEP $3
    if(NF!=4 || !(key in expected) || seen[key]++ || ($4!="NA" && $4!~/^-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/))bad++
    if(key in ref){
        diff=$4-ref[key];if(diff<0)diff=-diff
        if(($4=="NA")!=(ref[key]=="NA") || diff>1e-9){print "mismatch",$1,$2,$3,$4,ref[key];bad++}
        if(diff>maximum)maximum=diff
        overlap++
    }
}
END {
    for(key in expected)if(!(key in seen))bad++
    printf "Q5 rows %d, Q4 overlap %d, maximum absolute difference %.17g, failures %d\n",length(seen),overlap,maximum,bad
    if(length(seen)!=2615 || overlap!=152 || bad)exit 1
}
