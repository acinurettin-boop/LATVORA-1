"""Opt-in per-(delay,horizon) detached statistics, with explicit untempered NLL."""
from __future__ import annotations
import math
import torch

# Column order is a checkpoint contract. Grouped by actual sampled d,h
# rather than the position of the query in a batch (positions rotate).
FIELDS=("n", "weighted_nll_sum", "weighted_crps_sum", "weighted_brier_sum",
        "max_abs_standardized_target", "max_nll")
class HorizonLossDiagnostics:
    def __init__(self,state=None):
        self.cells={}
        self.untempered={}
        if state is not None:
            for key,value in state.items():
                if key=="_untempered":
                    for cell,row in value.items():
                        d,h=map(int,cell.split(","))
                        if d<0 or h<=0 or len(row)!=4:
                            raise ValueError("invalid untempered horizon diagnostics checkpoint")
                        self.untempered[d,h]=[int(row[0]),float(row[1]),
                            float("-inf") if row[2] is None else float(row[2]),int(row[3])]
                    continue
                d,h=map(int,key.split(","))
                if d<0 or h<=0 or len(value)!=len(FIELDS):
                    raise ValueError("invalid horizon diagnostics checkpoint")
                self.cells[d,h]=[int(value[0]), *map(float,value[1:4]),
                                 *[float("-inf") if v is None else float(v) for v in value[4:]]]

    @torch.no_grad()
    def observe(self, d, h, valid, z, nll, crps, brier_term, w_nll, w_crps,
                *, raw_nll=None, tempered=None):
        # All columns are [B,Q]. Mask invalid labels BEFORE reductions.
        # One small device->CPU transfer per diagnostic batch; opt-in only.
        # Cell averages use counts, not horizon_loss_power (which weights the
        # combined training objective); rank/regularizers are not allocated to cells.
        if valid.ndim!=2 or valid.shape!=z.shape or len(d)!=valid.shape[1] or len(h)!=len(d):
            raise ValueError("horizon diagnostic query shape")
        zeros=z.new_zeros(valid.shape)
        neginf=z.new_full((),float("-inf"))
        def sums(x,weight):
            if x is None:return zeros.sum(0,dtype=torch.float64)
            return torch.where(valid,x.detach()*weight,zeros).sum(0,dtype=torch.float64)
        mx_nll=neginf.expand(valid.shape[1]) if nll is None else torch.where(valid,nll.detach(),neginf).amax(0)
        columns=(valid.sum(0).double(),sums(nll,w_nll),sums(crps,w_crps),
                 sums(brier_term,1.),torch.where(valid,z.detach().abs(),neginf).amax(0).double(),mx_nll.double())
        if raw_nll is not None:
            columns += (sums(raw_nll,w_nll),torch.where(valid,raw_nll.detach(),neginf).amax(0).double(),
                        (tempered & valid).sum(0).double())
        columns=torch.stack(columns).detach().cpu().numpy()
        for i,(delay,horizon) in enumerate(zip(d,h,strict=True)):
            c=columns[:,i]
            if c[0]==0:continue
            key=(int(delay),int(horizon))
            row=self.cells.setdefault(key,[0,0.,0.,0.,float("-inf"),float("-inf")])
            row[0]+=int(c[0])
            for j in (1,2,3):row[j]+=float(c[j])
            for j in (4,5):row[j]=max(row[j],float(c[j]))
            if raw_nll is not None:
                raw=self.untempered.setdefault(key,[0,0.,float("-inf"),0])
                raw[0]+=int(c[0]);raw[1]+=float(c[6]);raw[2]=max(raw[2],float(c[7]));raw[3]+=int(c[8])

    def snapshot(self):
        result={f"{d},{h}":[v if math.isfinite(v) else None for v in row] for (d,h),row in sorted(self.cells.items())}
        if self.untempered:
            result["_untempered"]={f"{d},{h}":[v if math.isfinite(v) else None for v in row]
                                   for (d,h),row in sorted(self.untempered.items())}
        return result

    def report(self):
        snap=self.snapshot()
        untemp=snap.get("_untempered",{})
        result={}
        for key,row in snap.items():
            if key=="_untempered":continue
            n,nll,crps,brier,zmax,nmax=row
            result[key]={"valid_labels":n,"weighted_nll":nll/n,"weighted_crps":crps/n,
                         "weighted_brier":brier/n,"data_loss":(nll+crps+brier)/n,
                         "max_abs_standardized_target":zmax,"max_valid_nll":nmax}
            if key in untemp:
                count,total,mx,tempered=untemp[key]
                result[key]["untempered"]={"valid_labels":count,"coverage_fraction":count/n if n else 0.,
                    "weighted_nll":total/count if count else None,"max_valid_nll":mx,"tempered_valid_labels":tempered}
        return result
