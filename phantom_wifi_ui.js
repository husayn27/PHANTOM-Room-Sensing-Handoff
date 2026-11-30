/* Wi-Fi view shares Studio's existing controls and polling loop. */
(() => {
  const el = id => document.getElementById(id);
  const names = {wifi: 'Wi-Fi Only', radar: 'Radar Only', combined: 'Combined Sensor Fusion'};
  const fmt = (x,n=2) => x == null ? '—' : Number(x).toFixed(n);
  const percent = x => x == null ? '—' : `${Math.round(100*x)}%`;
  el('inferenceMode').onchange = async event => {
    await request('inference_mode', {mode:event.target.value});
    await fetchState();
  };
  el('wifiEmptyReference').onclick = async () => {
    await request('wifi_empty_reference', {confirmed_empty:true});
    await fetchState();
  };
  function matrix(id, data, fixed, transpose=false) {
    const c=el(id), ctx=c.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle='#0d131d';ctx.fillRect(0,0,c.width,c.height);
    if (!data || !data.length || !data[0].length) return;
    const values=data.flat(), lo=fixed ? fixed[0] : Math.min(...values), hi=fixed ? fixed[1] : Math.max(...values);
    const rows=data.length, cols=data[0].length;
    for (let r=0;r<rows;r++) for(let k=0;k<cols;k++) {
      const t=Math.max(0,Math.min(1,(data[r][k]-lo)/Math.max(1e-8,hi-lo)));
      ctx.fillStyle=`hsl(${230-210*t} 75% ${15+45*t}%)`;
      const x=transpose?r:k,y=transpose?cols-1-k:r;
      const nx=transpose?rows:cols,ny=transpose?cols:rows;
      ctx.fillRect(x*c.width/nx,y*c.height/ny,Math.ceil(c.width/nx),Math.ceil(c.height/ny));
    }
  }
  function lines(id, series, bars=false) {
    const c=el(id),ctx=c.getContext('2d');if(!ctx)return;
    ctx.fillStyle='#0d131d';ctx.fillRect(0,0,c.width,c.height);
    series.forEach((v,j)=>{
      if(!v || !v.length)return;
      const lo=Math.min(...v),hi=Math.max(...v),height=c.height-24;
      ctx.strokeStyle=j?'#4dd099':'#6bb4ff';ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();
      v.forEach((x,i)=>{
        const px=10+i*(c.width-20)/Math.max(1,v.length-1),py=c.height-12-(x-lo)/Math.max(1e-8,hi-lo)*height;
        if(bars)ctx.fillRect(px,py,Math.max(1,(c.width-20)/v.length-1),c.height-12-py);
        else if(i)ctx.lineTo(px,py);else ctx.moveTo(px,py);
      });ctx.stroke();
    });
  }
  window.renderWifi = s => {
    const comp=s.comparison, env=s.environment || {};
    el('inferenceMode').value=s.inference_mode || 'combined';
    el('wifiEnvironment').textContent=`${env.name || env.id || 'Environment'} · ${s.input_source || s.mode}`;
    el('wifiDisagreement').textContent=comp ? (comp.disagreement ? 'Sensors disagree' : 'No occupancy disagreement') : 'Waiting for predictions';
    el('wifiDisagreement').style.color=comp?.disagreement?'var(--warn)':'var(--text-muted)';
    const host=el('modalityComparison');host.replaceChildren();
    Object.entries(names).forEach(([key,name])=>{
      const d=comp?.predictions?.[key] || {},card=document.createElement('div');
      card.style.cssText=`padding:12px;border:1px solid ${s.inference_mode===key?'var(--primary)':'var(--border)'};border-radius:6px;`;
      const title=document.createElement('strong');title.textContent=name;card.appendChild(title);
      const label=document.createElement('div');label.className='metric-big';label.style.fontSize='1.3rem';label.textContent=`${d.occupancy || 'UNKNOWN'} · ${d.label || 'UNKNOWN'}`;card.appendChild(label);
      const details=document.createElement('div');details.style.cssText='font-size:.8rem;line-height:1.6';
      const p=d.probabilities || {};
      details.textContent=`P(occupied) ${percent(d.p_occupied)} · occupancy confidence ${percent(d.occupancy_confidence)} · ${d.uncertain?'UNCERTAIN':'model decision'}\nEmpty ${percent(p.EMPTY)} / Still ${percent(p.STATIONARY)} / Walking ${percent(p.WALKING)}\nInference ${fmt(d.compute_ms)} ms · ${d.reason || d.basis || 'Waiting'}`;
      details.style.whiteSpace='pre-line';card.appendChild(details);host.appendChild(card);
    });
    const w=s.wifi || {};
    el('wifiStatus').textContent=w.available ? 'Live CSI signal available · model accuracy unvalidated in this environment' : (w.reason || 'Waiting for CSI');
    el('wifiMetrics').textContent=`Acquisition ${fmt(w.observed_hz)} Hz · packet interval p95 ${fmt(w.timestamp_interval_ms?.p95)} ms · counter gap fraction ${percent(w.sequence_gap_fraction)} · motion index ${fmt(w.motion_index,3)} · diagnostics ${fmt(w.compute_ms)} ms · empty-reference change ${fmt(w.environmental_change_db)} dB`;
    const transitions=comp?.predictions?.wifi?.transitions;
    el('wifiTransitions').textContent=`Wi-Fi transition state: ${transitions?.state || 'UNKNOWN'} · ${(transitions?.events || []).map(e=>e.kind).join(', ') || 'No inferred transitions'} · estimated, not doorway ground truth`;
    el('wifiModelStatus').textContent=w.neural_status || 'No CSI neural model deployed';
    const cal=s.wifi_calibration || {};
    el('wifiCalibrationStatus').textContent=`${cal.state || 'NOT_STARTED'} · ${fmt(cal.remaining_s,1)} s remaining · ${cal.reason || cal.instruction || ''}`;
    el('wifiEmptyReference').disabled=s.input_source!=='LIVE_HARDWARE' || s.is_simulated || ['COUNTDOWN','RECORDING'].includes(cal.state);
    const research=s.wifi_research;
    el('wifiResearchStatus').textContent=research ? research.caveat : 'Research comparison not loaded';
    const tableHost=el('wifiResearchTable');tableHost.replaceChildren();
    if(research){
      const table=document.createElement('table'),header=document.createElement('tr');
      ['Model','Accuracy','Macro F1','Precision','Recall','Inference ms','Model bytes','Windows'].forEach(text=>{const th=document.createElement('th');th.textContent=text;header.appendChild(th);});
      table.appendChild(header);
      Object.entries(research.models || {}).forEach(([name,m])=>{
        const row=document.createElement('tr');
        [name,percent(m.accuracy),fmt(m.macro_f1,3),fmt(m.precision,3),fmt(m.recall,3),fmt(m.inference_median_ms,3),m.parameter_or_serialized_bytes,m.n].forEach(text=>{const td=document.createElement('td');td.textContent=String(text);row.appendChild(td);});
        table.appendChild(row);
      });tableHost.appendChild(table);
    }
    if(currentTab!=='page-wifi')return;
    matrix('wifiHeatmap',w.raw_amplitude,null,true);
    matrix('wifiFilteredHeatmap',w.filtered_shape_db,[-6,6],true);
    matrix('wifiSpectrogram',w.spectrogram_db,null,true);
    matrix('wifiCorrelation',w.correlation,[-1,1]);
    lines('wifiSignals',[w.raw_signal,w.filtered_signal]);
    lines('wifiVariance',[w.variance],true);
    const f=w.frequencies_hz || [];
    el('wifiFrequencyAxis').textContent=f.length?`Frequency: 0–${fmt(f[f.length-1])} Hz (vertical). Time: ${fmt((w.spectrogram_times_s || [])[0])}–0 seconds (horizontal).`:'At least 20 contiguous packets required for a spectrum.';
  };
})();
