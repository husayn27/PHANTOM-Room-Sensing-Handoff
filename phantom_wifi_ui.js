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
  el('sensingMode').onchange = async event => {
    // Advisory/display-scoped switch; the live pipeline is never re-routed.
    await request('sensing_mode', {mode:event.target.value});
    await fetchState();
  };
  const statusBadge = status => {
    const cls = status==='validated' ? 'tag tag-live' : status==='experimental' ? 'tag tag-sim' : 'tag tag-neutral';
    const label = status==='not-measured' ? 'NOT MEASURED' : status.toUpperCase();
    return `<span class="${cls}">${label}</span>`;
  };
  function renderSensingModes(sm) {
    const select=el('sensingMode');
    select.replaceChildren();
    Object.values(sm.modes || {}).forEach(m=>{
      const opt=document.createElement('option');
      opt.value=m.id;opt.textContent=m.display_name;opt.selected=m.id===sm.active;
      select.appendChild(opt);
    });
    const active=(sm.modes || {})[sm.active];
    el('sensingModeBadges').innerHTML=active ? statusBadge(active.status) : '';
    el('sensingModeNote').textContent=sm.note || 'Advisory only — does not re-route the live prediction pipeline.';
    const host=el('sensingModeEvidence');host.replaceChildren();
    if(!active) return;
    const notes=document.createElement('p');notes.className='text-muted';notes.textContent=active.notes;host.appendChild(notes);
    const list=document.createElement('div');list.style.cssText='font-size:.8rem;line-height:1.7';
    (active.evidence || []).forEach(ev=>{
      const row=document.createElement('div');
      const value=ev.missing ? `missing (${ev.detail || 'no file'})` : (Array.isArray(ev.value) ? ev.value.map(x=>fmt(x,3)).join(' – ') : (typeof ev.value==='number' ? fmt(ev.value,3) : String(ev.value)));
      row.textContent=`${ev.metric}: ${value} · source: ${ev.source_path}`;
      if(ev.missing) row.style.color='var(--warn)';
      list.appendChild(row);
    });
    host.appendChild(list);
  }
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
    el('wifiDisagreement').textContent=comp ? (comp.disagreement ? `Sensors disagree${comp.disagreement_kind?` (${comp.disagreement_kind.toLowerCase()})`:''}${comp.disagreement_detail?`: ${comp.disagreement_detail}`:''}` : 'No cross-modal disagreement') : 'Waiting for predictions';
    el('wifiDisagreement').style.color=comp?.disagreement?'var(--warn)':'var(--text-muted)';
    const host=el('modalityComparison');host.replaceChildren();
    Object.entries(names).forEach(([key,name])=>{
      const d=comp?.predictions?.[key] || {},card=document.createElement('div');
      const active=s.inference_mode===key;
      card.style.cssText=`padding:12px;border:1px solid ${active?'var(--primary)':'var(--border)'};border-radius:6px;`;
      const title=document.createElement('strong');title.textContent=name;card.appendChild(title);
      if(active){
        const badge=document.createElement('span');badge.className='tag tag-live';badge.style.marginLeft='8px';
        badge.textContent='ACTIVE DECISION ENGINE';card.appendChild(badge);
      } else {
        const badge=document.createElement('span');badge.className='tag tag-neutral';badge.style.marginLeft='8px';
        badge.textContent='comparison';card.appendChild(badge);
      }
      const label=document.createElement('div');label.className='metric-big';label.style.fontSize='1.3rem';label.textContent=`${d.occupancy || 'UNKNOWN'} · ${d.label || 'UNKNOWN'}`;card.appendChild(label);
      const details=document.createElement('div');details.style.cssText='font-size:.8rem;line-height:1.6';
      const p=d.probabilities || {};
      details.textContent=`P(occupied) ${percent(d.p_occupied)} · occupancy confidence ${percent(d.occupancy_confidence)} · ${d.uncertain?'UNCERTAIN':'model decision'}\nEmpty ${percent(p.EMPTY)} / Still ${percent(p.STATIONARY)} / Walking ${percent(p.WALKING)}\nInference ${fmt(d.compute_ms)} ms · ${d.reason || d.basis || 'Waiting'}`;
      details.style.whiteSpace='pre-line';card.appendChild(details);host.appendChild(card);
    });
    // Decision-history timeline: one occupancy lane per pipeline, disagreement marks on top.
    const hist=s.decision_history || [];
    const hc=el('modalityHistory'),hctx=hc?.getContext('2d');
    if(hctx){
      hctx.fillStyle='#0d131d';hctx.fillRect(0,0,hc.width,hc.height);
      const lanes=[['wifi','Wi-Fi'],['radar','Radar'],['combined','Combined']];
      const colors={OCCUPIED:'#6bb4ff',VACANT:'#3f8f6f',UNKNOWN:'#3a4556'};
      lanes.forEach(([key,label],li)=>{
        const y=8+li*30,laneH=22;
        hctx.fillStyle='var(--text-muted)';hctx.font='10px sans-serif';hctx.fillText(label,4,y+laneH-8);
        hist.forEach((row,i)=>{
          const x=50+i*(hc.width-56)/Math.max(1,hist.length-1);
          hctx.fillStyle=colors[row[key]?.occupancy]||colors.UNKNOWN;
          hctx.fillRect(x,y,Math.max(1.5,(hc.width-56)/Math.max(1,hist.length)),laneH-4);
        });
      });
      hctx.fillStyle='#e0a13e';
      hist.forEach((row,i)=>{
        if(!row.disagreement)return;
        const x=50+i*(hc.width-56)/Math.max(1,hist.length-1);
        hctx.fillRect(x,2,2,6);
      });
    }
    // P(occupied) timeline per pipeline.
    const pc=el('modalityProbability'),pctx=pc?.getContext('2d');
    if(pctx){
      pctx.fillStyle='#0d131d';pctx.fillRect(0,0,pc.width,pc.height);
      const series=[['wifi','#6bb4ff'],['radar','#4dd099'],['combined','#e0a13e']];
      pctx.strokeStyle='#3a4556';pctx.beginPath();
      pctx.moveTo(40,pc.height/2);pctx.lineTo(pc.width-6,pc.height/2);pctx.stroke();
      series.forEach(([key,color])=>{
        const pts=hist.map(r=>r[key]?.p_occupied).filter(v=>v!==null&&v!==undefined);
        if(pts.length<2)return;
        pctx.strokeStyle=color;pctx.beginPath();
        let started=false;
        hist.forEach((row,i)=>{
          const v=row[key]?.p_occupied;if(v===null||v===undefined)return;
          const x=40+i*(pc.width-48)/Math.max(1,hist.length-1),y=pc.height-8-v*(pc.height-18);
          if(started)pctx.lineTo(x,y);else{pctx.moveTo(x,y);started=true;}
        });pctx.stroke();
      });
      pctx.font='10px sans-serif';
      series.forEach(([key,color],i)=>{pctx.fillStyle=color;pctx.fillText(key,6,12+i*12);});
    }
    // CSI signal quality: motion intensity (left axis) + measured acquisition rate.
    const sig=s.signal_history || [];
    const qc=el('wifiSignalQuality'),qctx=qc?.getContext('2d');
    if(qctx){
      qctx.fillStyle='#0d131d';qctx.fillRect(0,0,qc.width,qc.height);
      const motion=sig.map(r=>r.motion_index).filter(v=>v!==null&&v!==undefined);
      const mMax=Math.max(0.05,...motion);
      const draw=(get,color,scale)=>{
        qctx.strokeStyle=color;qctx.beginPath();let started=false;
        sig.forEach((row,i)=>{
          const v=get(row);if(v===null||v===undefined)return;
          const x=8+i*(qc.width-16)/Math.max(1,sig.length-1),y=qc.height-8-v*scale*(qc.height-18);
          if(started)qctx.lineTo(x,y);else{qctx.moveTo(x,y);started=true;}
        });qctx.stroke();
      };
      if(sig.length>1){
        draw(r=>r.motion_index,'#6bb4ff',1/mMax);
        draw(r=>r.observed_hz,'#4dd099',1/25);
      }
      qctx.font='10px sans-serif';qctx.fillStyle='#6bb4ff';qctx.fillText(`motion index (peak ${mMax.toFixed(3)})`,8,12);
      qctx.fillStyle='#4dd099';qctx.fillText('acquisition Hz (25 full scale)',8,24);
    }
    const events=s.disagreement_events || [];
    el('disagreementEvents').textContent=events.length
      ? events.map(e=>`${new Date(e.t_ns/1e6).toLocaleTimeString()} · ${e.kind} · ${e.detail}${e.active_mode?` · active: ${e.active_mode}`:''}`).join('  |  ')
      : 'No cross-modal disagreement events recorded.';
    // Fusion quality indicators (fusionq-01): advisory only, deployed fusion unchanged.
    const fq=s.fusion_quality || {}, fqBody=el('fusionQualityBody');
    fqBody.replaceChildren();
    const fqCal=fq.calibrator || {}, fqRef=fq.reference_ece_corr01 || {}, fqRoll=fq.rolling_disagreement || {};
    const fqAdd=(text,cls)=>{const p=document.createElement('p');if(cls)p.className=cls;p.textContent=text;fqBody.appendChild(p);};
    if(fqCal.status==='loaded'){
      el('fusionQualityStatus').textContent=`Calibrator loaded (${fqCal.method || 'isotonic'}, n=${fqCal.n ?? '—'} training-fold windows) · deployed fusion unchanged`;
    } else {
      el('fusionQualityStatus').textContent=`Calibrator missing — ${fqCal.reason || 'artifact not loaded'} · indicators below are raw-only`;
    }
    const wifiPred=comp?.predictions?.wifi || {};
    fqAdd(`Live CSI confidence: raw P(occupied) ${percent(wifiPred.p_occupied)} · calibrated P(occupied) ${percent(wifiPred.p_occupied_calibrated)} (calibrated value is display-only and never enters any decision).`);
    if(fqCal.training_fold_ece_raw!=null) fqAdd(`Training-fold calibration error (ECE): raw ${fmt(fqCal.training_fold_ece_raw,3)} → calibrated ${fmt(fqCal.training_fold_ece_calibrated,3)} (in-sample on the fitting predictions, optimistic).`);
    if(fqRef.corr_only_rf!=null) fqAdd(`corr-01 reference ECEs: corr_only_rf ${fmt(fqRef.corr_only_rf,3)} · deployed_features_rf ${fmt(fqRef.deployed_features_rf,3)} (same legacy 5 Hz session, training folds only).`);
    fqAdd(`Trailing ${Math.round((fqRoll.window_s || 1800)/60)} min: ${fqRoll.disagreements ?? 0} cross-modal disagreements in ${fqRoll.decisions ?? 0} decisions (${percent(fqRoll.disagreement_rate)}) · fraction with CSI raw confidence < ${fqRoll.low_confidence_threshold ?? 0.5}: ${percent(fqRoll.low_confidence_fraction)}.`);
    fqAdd(fq.note || 'ADVISORY / EXPERIMENTAL: deployed fusion and all decision paths are unchanged; these are calibration and monitoring indicators only.','text-muted');
    // Wi-Fi-only mode: radar-derived spatial estimates must not read as Wi-Fi localization.
    const wifiMode=s.inference_mode==='wifi';
    const note=el('wifiSpatialNote');if(note)note.style.display=wifiMode?'block':'none';
    const spatialTab=document.querySelector('.tab-btn[data-tab="page-spatial"]');
    if(spatialTab){
      spatialTab.style.opacity=wifiMode?'0.55':'1';
      spatialTab.title=wifiMode?'Radar-derived estimates; not available from Wi-Fi-only sensing':'';
    }
    const w=s.wifi || {};
    el('wifiStatus').textContent=w.available ? 'Live CSI signal available · model accuracy unvalidated in this environment' : (w.reason || 'Waiting for CSI');
    el('wifiMetrics').textContent=`Acquisition ${fmt(w.observed_hz)} Hz · packet interval p95 ${fmt(w.timestamp_interval_ms?.p95)} ms · counter gap fraction ${percent(w.sequence_gap_fraction)} · motion index ${fmt(w.motion_index,3)} · diagnostics ${fmt(w.compute_ms)} ms · empty-reference change ${fmt(w.environmental_change_db)} dB`;
    const transitions=comp?.predictions?.wifi?.transitions;
    el('wifiTransitions').textContent=`Wi-Fi transition state: ${transitions?.state || 'UNKNOWN'} · ${(transitions?.events || []).map(e=>e.kind).join(', ') || 'No inferred transitions'} · estimated, not doorway ground truth`;
    el('wifiModelStatus').textContent=w.neural_status || 'No CSI neural model deployed';
    const cal=s.wifi_calibration || {};
    el('wifiCalibrationStatus').textContent=`${cal.state || 'NOT_STARTED'} · ${fmt(cal.remaining_s,1)} s remaining · ${cal.reason || cal.instruction || ''}`;
    el('wifiEmptyReference').disabled=s.input_source!=='LIVE_HARDWARE' || s.is_simulated || ['COUNTDOWN','RECORDING'].includes(cal.state);
    if(s.sensing_modes) renderSensingModes(s.sensing_modes);
    const research=s.wifi_research;
    el('wifiResearchStatus').textContent=research ? research.caveat : 'Capability study not loaded';
    // Pre-registered capability verdict (numbers read from the run-03 results file served in state).
    const promo=research?.promotion, rule=research?.promotion_rule, deployed=research?.cv?.rf_deployed;
    el('wifiVerdict').textContent=promo ? `Verdict: ${promo.verdict} · ${promo.multiplicity_note || ''}` : 'Verdict unavailable (results file missing)';
    const verdictBody=el('wifiVerdictBody');verdictBody.replaceChildren();
    if(research && promo && rule && deployed){
      const ci=deployed.macro_f1_ci95 || [];
      const lines=[
        `Pre-registered rule: candidates must beat the deployed baseline (${rule.baseline}) by at least ${fmt(rule.min_macro_f1_gain,2)} macro F1 with a cluster-bootstrap CI excluding zero, positive gain in every fold, and no regression on the external cohort. Action on any outcome: ${rule.action}`,
        `Deployed baseline on P7: macro F1 ${fmt(deployed.macro_f1,3)} [${fmt(ci[0],3)}, ${fmt(ci[1],3)}] · occupancy false-empty rate ${percent(deployed.occupancy_false_empty_rate)} · n=${deployed.n} windows`,
        `Source: experiments/wifi-research/20261129-run-03/results.json`,
      ];
      lines.forEach(text=>{const p=document.createElement('p');p.textContent=text;p.style.fontSize='.85rem';verdictBody.appendChild(p);});
      const candidates=(promo.per_candidate || []).map(c=>`${c.model}: gain ${fmt(c.cv_gain,3)} [${fmt((c.gain_ci95||[])[0],3)}, ${fmt((c.gain_ci95||[])[1],3)}] ${c.passes?'PASSES':'fails'}`);
      if(candidates.length){const p=document.createElement('p');p.className='text-muted';p.style.whiteSpace='pre-line';p.textContent=candidates.join('\n');verdictBody.appendChild(p);}
    }
    const tableHost=el('wifiResearchTable');tableHost.replaceChildren();
    if(research && research.cv){
      const table=document.createElement('table'),header=document.createElement('tr');
      ['Model','Role','Accuracy','Macro F1','Macro F1 CI95','Occupancy acc','False-empty rate','Inference ms','Windows'].forEach(text=>{const th=document.createElement('th');th.textContent=text;header.appendChild(th);});
      table.appendChild(header);
      Object.entries(research.cv).forEach(([name,m])=>{
        const row=document.createElement('tr');
        const ci=m.macro_f1_ci95 || [];
        [name,m.role || 'candidate',percent(m.accuracy),fmt(m.macro_f1,3),`[${fmt(ci[0],3)}, ${fmt(ci[1],3)}]`,percent(m.occupancy_accuracy),percent(m.occupancy_false_empty_rate),fmt(m.inference_median_ms,3),m.n].forEach(text=>{const td=document.createElement('td');td.textContent=String(text);row.appendChild(td);});
        table.appendChild(row);
      });tableHost.appendChild(table);
    }
    // External-cohort and cross-room generalization (NOT_MEASURED badges where applicable).
    const cross=s.wifi_crossroom, ext=research?.external;
    const crossroomStatus=el('wifiCrossroomStatus'), crossBody=el('wifiCrossroomBody');
    crossBody.replaceChildren();
    if(!cross && !ext){
      crossroomStatus.textContent='Generalization results not loaded';
    } else {
      const labeled=cross?.headline?.labeled_crossroom_accuracy;
      crossroomStatus.innerHTML=`Bedroom labeled cross-room accuracy: ${labeled==='NOT_MEASURED' ? '<span class="tag tag-neutral">NOT MEASURED</span>' : (labeled ?? '<span class="tag tag-neutral">NOT MEASURED</span>')}`;
      const add=text=>{const p=document.createElement('p');p.style.fontSize='.85rem';p.textContent=text;crossBody.appendChild(p);};
      if(ext){
        const un=ext.variants?.unadapted?.rf_deployed, sn=ext.variants?.session_robust?.logistic_new;
        add(`External Nov-18 cohort (${ext.session_id || 'session'}): unadapted deployed model macro F1 ${fmt(un?.macro_f1,3)} — near chance. Unsupervised per-session normalization (not pre-registered): logistic_new macro F1 ${fmt(sn?.macro_f1,3)}, occupancy accuracy ${percent(sn?.occupancy_accuracy)}, FPR ${percent(sn?.occupancy_fpr)}.`);
      }
      if(cross){
        const sh=cross.shift?.summary || {};
        add(`Cross-room to bedroom: ${cross.caveat || ''}`);
        add(`Distribution shift: median |standardized shift| ${fmt(sh.median_abs_standardized_shift,2)} std · p90 ${fmt(sh.p90_abs_standardized_shift,2)} · max ${fmt(sh.max_abs_standardized_shift,2)}. Thresholds trained in the original room do not transfer.`);
        add(`Source: experiments/wifi-research/20261130-crossroom-01/results.json`);
      }
    }
    if(currentTab!=='page-wifi')return;
    matrix('wifiHeatmap',w.raw_amplitude,null,true);
    const ph=w.phase || {};
    matrix('wifiPhaseHeatmap',ph.available ? ph.wrapped : null,[-Math.PI,Math.PI],true);
    el('wifiPhaseStatus').textContent=ph.available
      ? `Carrier-referenced sanitized phase · ${ph.packets} packets · 1 s phase coherence ${fmt(ph.coherence_1s,3)} (1.0 = perfectly stable). EXPERIMENTAL display — not an input to any deployed decision.`
      : `Phase unavailable: ${ph.reason || 'no decodable payloads'}.`;
    const per=w.periodic || {};
    const perStatus=el('wifiPeriodicStatus'), perBody=el('wifiPeriodicBody');
    perBody.replaceChildren();
    if(!per.status){
      perStatus.textContent='Periodic analysis not reported';
    } else {
      const badge=per.status==='candidate'
        ? '<span class="tag tag-sim">CANDIDATE — research detection</span>'
        : (per.status==='unreliable' ? '<span class="tag tag-neutral">NO CANDIDATE</span>'
           : '<span class="tag tag-neutral">UNAVAILABLE</span>');
      perStatus.innerHTML=`${badge} ${per.freq_hz!=null ? `· ${fmt(per.freq_hz,3)} Hz · confidence ${fmt(per.confidence,2)} · agreement ${fmt(per.agreement,2)}` : ''}${per.elapsed_ms!=null ? ` · ${fmt(per.elapsed_ms,1)} ms` : ''}`;
      (per.reasons || []).forEach(r=>{
        const p=document.createElement('p');p.style.cssText='margin:2px 0;color:var(--text-muted)';p.textContent=r;perBody.appendChild(p);
      });
      if(per.status==='candidate'){
        const warn=document.createElement('p');warn.style.cssText='margin:4px 0;color:var(--warn);font-weight:600';
        warn.textContent='Candidate periodic component only — this is not a breathing measurement and must not be treated as one.';
        perBody.appendChild(warn);
      }
    }
    matrix('wifiFilteredHeatmap',w.filtered_shape_db,[-6,6],true);
    matrix('wifiSpectrogram',w.spectrogram_db,null,true);
    matrix('wifiCorrelation',w.correlation,[-1,1]);
    lines('wifiSignals',[w.raw_signal,w.filtered_signal]);
    lines('wifiVariance',[w.variance],true);
    const f=w.frequencies_hz || [];
    el('wifiFrequencyAxis').textContent=f.length?`Frequency: 0–${fmt(f[f.length-1])} Hz (vertical). Time: ${fmt((w.spectrogram_times_s || [])[0])}–0 seconds (horizontal).`:'At least 20 contiguous packets required for a spectrum.';
  };
})();
