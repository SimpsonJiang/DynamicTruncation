"""Isolate the contribution of root orientation to observed relative-height errors."""
import numpy as np
from decode import EXAMPLES, Kinematics, OUT, standing
from training import write


def main():
    kin=Kinematics()
    assert [kin.model.joint(i).name for i in range(7)]==["rootx","rootz","rooty","waist","hip","knee","ankle"]
    rows=[]
    for src in ("cc_good","cq_good"):
        with np.load(OUT/f"trajectory_{src}.npz") as f:
            mask=f["reward"]>=1
            truth=f["position"][1:][mask]; actual=f["last_hvr"][:,:,:2][mask]
        for label in EXAMPLES:
            with np.load(OUT/f"decode_{label}_on_{src}.npz") as f:
                pred=f["position"][mask]; vel=f["velocity"][mask]; original=f["hv"][mask]
            corrected=pred.copy()
            corrected[:,1]=truth[:,1]  # rooty (torso world pitch), keeping every other decoder output fixed.
            corrected_h=kin.measure(corrected,vel)[:,0]
            wrap=lambda d: np.arctan2(np.sin(d),np.cos(d))
            rows.append(dict(source=src,model=label,n=len(original),
                             abs_true_pitch_rad_median=np.median(np.abs(truth[:,1])),
                             pitch_mae_unwrapped_rad=np.abs(pred[:,1]-truth[:,1]).mean(),
                             pitch_mae_wrapped_deg=np.rad2deg(np.abs(wrap(pred[:,1]-truth[:,1])).mean()),
                             knee_mae_wrapped_deg=np.rad2deg(np.abs(wrap(pred[:,4]-truth[:,4])).mean()),
                             rootz_mae_m=np.abs(pred[:,0]-truth[:,0]).mean(),
                             original_height_mae=np.abs(original[:,0]-actual[:,0]).mean(),
                             corrected_height_mae=np.abs(corrected_h-actual[:,0]).mean(),
                             original_stand=standing(original[:,0]).mean(),
                             corrected_stand=standing(corrected_h).mean()))
    write("pose_orientation_check.csv",rows)


if __name__=="__main__":
    main()
