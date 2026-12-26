"""Offline event replay derived from the workspace experiment_video and stepper_force modules."""
from collections import deque
from pathlib import Path
import gzip, json, math
import pandas as pd

MAX_AGE_NS = 500_000_000
def fresh_force(status, now_ns):
    """A stepper heartbeat does not refresh the original force sample time."""
    if not status or status.get('force_monitor_enabled') is not True or status.get('connected') is not True:
        return None
    stamp, value = status.get('force_sample_monotonic_ns'), status.get('force_n')
    if (type(stamp) is int and 0 < stamp <= status['publish_monotonic_ns'] <= now_ns
            and now_ns - stamp <= MAX_AGE_NS and type(value) in (int, float) and math.isfinite(value)):
        return stamp, value
    return None

class Recording:
    """Causally reconstruct the November 22 GUI signals from receipt-time events."""

    def __init__(self, origin_ns, position_multiplier, original_gain):
        self.origin_ns = origin_ns
        self.position_multiplier = position_multiplier
        self.original_gain = original_gain
        self.pressure = 0.
        self.angle_zero = None
        self.bend = None
        self.control = None
        self.controls = deque(maxlen=32)
        self.forces = deque(maxlen=32)
        self.last_prediction = None
        self.force_source = None
        self.loss_ns = None
        self.integral_reference = None
        self.load_reference = None
        self.position = None
        self.contact = None
        self.force_terms = None

    def reset_force(self):
        self.integral_reference = None
        self.load_reference = None
        self.loss_ns = None
        self.force_terms = None

    def accept(self, row):
        channel, event = row['channel'], row['event']
        now = row['received_monotonic_ns']
        if channel == 'hardware' and event['kind'] == 'pressure':
            if event['write_status'] in ('sent_unverified', 'acknowledged'):
                self.pressure = event['pressure_command_bar']
                if self.pressure == 0.:
                    self.reset_force()
                    self.contact, self.position = False, None
        elif channel == 'bendlabs' and event.get('valid') is True:
            if event.get('dry_run') is True:
                raise ValueError('Expected a real Bend Labs recording')
            self.bend = event
            if self.angle_zero is None:
                self.angle_zero = event['y_deg']
        elif channel == 'angle_control':
            previous = self.control
            identity = ('source_run', 'gui_id', 'control_start_monotonic_ns')
            if (event['state'] != 'running' or previous is None
                    or previous['state'] != 'running'
                    or any(event.get(key) != previous.get(key) for key in identity)):
                self.reset_force()
                self.controls.clear()
            elif event['publish_monotonic_ns'] - previous['publish_monotonic_ns'] > 500_000_000:
                self.controls.clear()
                self.force_terms = None
            self.control = event
            if event.get('initial_y_deg') is not None:
                self.angle_zero = event['initial_y_deg']
            if event['state'] == 'running':
                self.controls.append(event)
        elif channel == 'stepper_status':
            if event.get('dry_run') is True:
                raise ValueError('Expected real load-cell readings')
            reading = fresh_force(event, now)
            if reading and (not self.forces or reading[0] > self.forces[-1][0]):
                self.forces.append(reading)
        elif channel == 'prediction':
            self.accept_prediction(event, now)

    def accept_prediction(self, event, now):
        stamp = event['publish_monotonic_ns']
        if self.last_prediction and stamp <= self.last_prediction['publish_monotonic_ns']:
            return
        self.last_prediction = event
        control = next((c for c in reversed(self.controls)
                        if c['publish_monotonic_ns'] <= stamp), None)
        integral = control.get('i_pos_rad_s') if control else None
        if (control is None or control.get('source_run') != event.get('source_run')
                or control.get('simulated') is not event.get('simulated')
                or stamp - control['publish_monotonic_ns'] > 150_000_000):
            integral = None
        valid = event.get('length_model_valid') is True
        present = event.get('length_model_present') if valid else None
        if self.pressure == 0. or (integral is not None and integral > 0.):
            present = False
        position = event.get('length_model_position_norm')
        self.contact = present
        self.position = 35. * (1. + position) if present and position is not None else None
        self.force_terms = None
        if self.pressure == 0.:
            return
        source = tuple(event.get(k) for k in (
            'source_run', 'predictor_id', 'length_model_id', 'reference_revision'))
        if source != self.force_source:
            self.reset_force()
            self.force_source = source
        if now - stamp > 500_000_000:
            self.contact, self.position = None, None
            self.loss_ns = None
            return
        if present is False:
            if self.loss_ns is None:
                self.loss_ns = stamp
            if stamp - self.loss_ns >= 500_000_000:
                self.integral_reference = self.load_reference = None
            return
        self.loss_ns = None
        if self.position is None:
            return
        if self.load_reference is None:
            self.load_reference = next((force for sample, force in reversed(self.forces)
                                        if 0 <= stamp - sample <= 250_000_000), math.nan)
        if integral is None or not math.isfinite(integral):
            return
        if self.integral_reference is None:
            self.integral_reference = integral
        change = self.integral_reference - integral
        
        self.force_terms = (stamp, self.load_reference, change, self.position, integral)

    def frame(self, now):
        bend = self.bend
        angle = None
        if bend and 0 <= now - bend['sample_monotonic_ns'] <= 500_000_000:
            angle = bend['y_deg'] - self.angle_zero
        load = None
        if self.forces and 0 <= now - self.forces[-1][0] <= 500_000_000:
            load = self.forces[-1][1]
        control_active = self.control is not None and self.control['state'] == 'running'
        target = self.control.get('alpha_d_deg') if control_active else None
        position, contact = self.position, self.contact
        prediction = self.last_prediction
        if prediction is None or now - prediction['publish_monotonic_ns'] > 1_000_000_000:
            position, contact = None, None
        if self.pressure == 0.:
            position, contact = None, False
        shifted_position = min(70., position * self.position_multiplier) if position is not None else None
        baseline, original_force, regressor = None, None, None
        change = integral = None
        if (self.force_terms and control_active
                and now - self.force_terms[0] <= 500_000_000 and self.pressure > 0.):
            _, baseline, change, force_position, integral = self.force_terms
            original_force = baseline + self.original_gain * force_position / 70. * change
            regressor = min(70., force_position * self.position_multiplier) / 70. * change
        return dict(
            time_s=(now - self.origin_ns) / 1e9, pressure_command_bar=self.pressure,
            angle_deg=angle, desired_angle_deg=target, contact_present=contact,
            contact_position_mm=shifted_position, original_contact_position_mm=position,
            measured_force_n=load, original_estimated_force_n=original_force,
            force_at_contact_n=baseline, force_regressor_rad_s=regressor,
            control_active=control_active, delta_integral_rad_s=change, matched_i_pos_rad_s=integral,
        )


ROOT = Path(__file__).resolve().parent
GAIN = 4.88
BEAM_MM = 70.0

def process(folder):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    origin = meta["origin_ns"]
    rec = Recording(origin, 1.0, GAIN)
    tick = origin
    output, loads, trials = [], {}, []
    active = False
    trial = 0
    start_id = None
    moving = False
    def frame(t):
        row = rec.frame(t)
        control = rec.control or {}
        pred = rec.last_prediction or {}
        row["trial"] = trial if row["control_active"] else None
        row["stepper_busy"] = moving
        row["load_sample_time_s"] = (rec.forces[-1][0]-origin)/1e9 if row["measured_force_n"] is not None else None
        for key in ("i_pos_rad_s","integral_bar","stiffness","kp","kv","ki","alpha_deg","error_deg","limited","raw_bar"):
            row[key] = control.get(key) if row["control_active"] else None
        row["length_model_id"] = pred.get("length_model_id")
        if pred and t - pred["publish_monotonic_ns"] <= 1_000_000_000:
            row["contact_score"] = pred.get("length_model_probability")
            row["joint_height_level"] = pred.get("joint_height_level") if row["contact_present"] else None
        row.pop("original_contact_position_mm")
        signed = row.pop("original_estimated_force_n")
        row["estimated_force_n"] = max(0.,signed) if signed is not None and math.isfinite(signed) else None
        x = row["contact_position_mm"]
        delta = row["delta_integral_rad_s"]
        if delta is not None and x and x>0:
            row["base_lever_n"] = max(0., .07334 * delta / (x/1000))
            row["tip_lever_n"] = max(0., .029088 * delta / (max(5.5,BEAM_MM-x)/1000))
            row["position_ratio_n"] = max(0., 2.89 * row["force_regressor_rad_s"])
        output.append(row)
    with gzip.open(folder/"events.jsonl.gz","rt",encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            now = event["received_monotonic_ns"]
            while tick < now:
                frame(tick)
                tick += 50_000_000
            e = event["event"]
            if event["channel"] == "stepper_status":
                moving = e.get("busy")
                sample = e.get("force_sample_monotonic_ns")
                value = e.get("force_n")
                if sample and value is not None and math.isfinite(value) and sample not in loads:
                    loads[sample] = dict(time_s=(sample-origin)/1e9,sample_monotonic_ns=sample,
                        measured_force_n=value,first_receipt_s=(now-origin)/1e9,
                        fresh_on_first_receipt=fresh_force(e,now) is not None,stepper_busy=moving)
            if event["channel"] == "angle_control":
                key=(e.get("gui_id"),e.get("control_start_monotonic_ns"))
                running=e["state"]=="running"
                if active and (not running or key!=start_id):
                    trials[-1]["end_s"]=(now-origin)/1e9
                if running and (not active or key!=start_id):
                    trial+=1
                    trials.append(dict(run_id=folder.name,trial=trial,start_s=(now-origin)/1e9,
                                       end_s=(meta["end_ns"]-origin)/1e9,initial_target_deg=e.get("alpha_d_deg")))
                active=running
                start_id=key
            rec.accept(event)
    while tick <= meta["end_ns"]:
        frame(tick)
        tick += 50_000_000
    df = pd.DataFrame(output)
    for key in ("base_lever_n","tip_lever_n","position_ratio_n","joint_height_level","contact_score"):
        if key not in df: df[key]=None
    df["trial"] = df.trial.astype("Int64")
    df["minus_i_pos_rad_s"] = -pd.to_numeric(df.i_pos_rad_s)
    measured = pd.DataFrame(loads.values()).sort_values("sample_monotonic_ns")
    valid = df.estimated_force_n.notna()
    assert df.loc[valid,"control_active"].all() and (df.loc[valid,"pressure_command_bar"]>0).all()
    assert (df.loc[valid,"estimated_force_n"]>=0).all()
    assert df.loc[valid,"contact_position_mm"].between(35,70).all()
    assert measured.sample_monotonic_ns.is_unique
    measured.to_csv(folder/"load_cell.csv",index=False)
    df.to_csv(folder/"replay_20hz.csv",index=False)
    def summary(group):
        pairs = group.measured_force_n.notna() & group.estimated_force_n.notna()
        return dict(estimated_frames=group.estimated_force_n.count(), paired_frames=pairs.sum(),
            ratio_only_paired_frames=(group.measured_force_n.notna() & group.position_ratio_n.notna()).sum(),
            paired_load_samples=group.loc[pairs,"load_sample_time_s"].nunique(),
            max_command_bar=group.pressure_command_bar.max(),
            targets_deg=" | ".join(f"{v:g}" for v in group.desired_angle_deg.dropna().unique()))
    for item in trials:
        item.update(summary(df[df.trial.eq(item["trial"])]))
    summary_data = summary(df)
    if summary_data["paired_frames"]:
        category = "paired"
    elif summary_data["ratio_only_paired_frames"]:
        category = "no_onset_load"
    else:
        category = "control_without_pair" if trials else "monitor_only"
    index=dict(run_id=folder.name,category=category,status=meta["status"],error=meta["error"],
          duration_s=round((meta["end_ns"]-origin)/1e9,3),control_starts=trial,
          unique_load_samples=len(measured),fresh_load_samples=measured.fresh_on_first_receipt.sum(),
          min_load_n=measured.measured_force_n.min(),max_load_n=measured.measured_force_n.max(),
          **summary_data,model_ids=" | ".join(df.length_model_id.dropna().unique()),
          csv="data/"+folder.name+"/replay_20hz.csv")
    return index,trials

if __name__ == "__main__":
    runs, episodes = [], []
    for directory in sorted((ROOT/"data").glob("20*")):
        overview, starts = process(directory)
        print(directory.name,overview["category"],overview["paired_frames"],flush=True)
        runs.append(overview)
        episodes.extend(starts)
    pd.DataFrame(runs).to_csv(ROOT/"runs.csv",index=False)
    pd.DataFrame(episodes).to_csv(ROOT/"control_starts.csv",index=False)
