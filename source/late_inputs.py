"""Summarise late-hold measurements from the matched 4 Hz endpoint table."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
d=pd.read_csv(root/'data'/'contact_index.csv')
parts=[]
for run,t in d.groupby('run'):
    cmd=pd.read_csv(root/'logs'/run/'commands.csv')
    c=cmd[cmd.reason=='command'].reset_index(drop=True)
    starts=c.host_monotonic_ns.to_numpy()
    t=t.copy()
    t['age']=(t.window_end_monotonic_ns-starts[t.hold-1])/1e9
    assert (t.window_end_monotonic_ns.to_numpy()<starts[t.hold]).all()
    parts.append(t[t.age>=4.0])
late=pd.concat(parts)
cols={'Vout2_residual_V':'residual_vout1_V','Vout3_residual_V':'residual_vout2_V','bend_y_residual_deg':'residual_tip_y_deg',
      'measured_Vout2_V':'measured_vout1_V','measured_Vout3_V':'measured_vout2_V','measured_tip_bending_y_deg':'measured_tip_y_deg',
      'expected_Vout2_V':'expected_vout1_V','expected_Vout3_V':'expected_vout2_V','expected_tip_bending_y_deg':'expected_tip_y_deg'}
g=late.rename(columns=cols).groupby(['placement','run','split','hold','pressure_command_bar','contact_label','physical_threshold_label'])
result=g[list(cols.values())].mean().join(g.size().rename('endpoints')).reset_index()
assert len(result)==600 and result.endpoints.between(3,5).all()
result.to_csv(root/'results'/'late_hold_inputs.csv',index=False)
print(result.endpoints.value_counts())
