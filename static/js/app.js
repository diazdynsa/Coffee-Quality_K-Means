let modelInfo = null;
let batchRows = [];
let selectedBatchFile = null;
let radarChart, pcaChart, batchChart, snakeChart, barChart, elbowChart, silhouetteChart;
const chartColors = {
  milk:"#F0E6D8", oat:"#B3A291", crema:"#D4A373", sage:"#7FA682",
  amber:"#D48B4B", border:"#3B2C22", panel:"#291E17"
};

Chart.defaults.color = chartColors.oat;
Chart.defaults.font.family = '"Plus Jakarta Sans", sans-serif';
Chart.defaults.plugins.legend.labels.usePointStyle = true;

document.querySelectorAll(".nav-link").forEach(button => button.addEventListener("click", () => {
  document.querySelectorAll(".nav-link").forEach(item => item.classList.remove("active"));
  document.querySelectorAll(".page-section").forEach(section => section.classList.remove("active"));
  button.classList.add("active");
  document.getElementById(button.dataset.section).classList.add("active");
  window.scrollTo({top:0, behavior:"smooth"});
}));

function toast(message) {
  const node = document.getElementById("toast");
  node.textContent = message;
  node.classList.add("show");
  setTimeout(() => node.classList.remove("show"), 3500);
}

async function fetchModelInfo() {
  const response = await fetch("/api/model-info");
  if (!response.ok) throw new Error("Metadata model gagal dimuat.");
  modelInfo = await response.json();
  buildSimulator();
  buildProfiles();
  buildMethodology();
  buildPcaChart();
}

function buildSimulator() {
  const ranges = modelInfo.feature_ranges;
  const sensory = document.getElementById("sensoryFields");
  const physical = document.getElementById("physicalFields");
  sensory.innerHTML = "";
  physical.innerHTML = "";

  modelInfo.active_sensory_cols.forEach(name => {
    const range = ranges[name];
    sensory.insertAdjacentHTML("beforeend", `
      <div class="slider-field">
        <label for="field-${name.replaceAll(" ","-")}"><span>${name}</span>
          <input type="number" id="number-${name.replaceAll(" ","-")}" data-feature="${name}" value="${range.median}" step="0.01" min="0" max="10">
        </label>
        <input type="range" id="field-${name.replaceAll(" ","-")}" data-feature="${name}" value="${range.median}" step="0.01" min="0" max="10">
      </div>`);
  });
  ["Moisture","Altitude"].forEach(name => {
    if (!modelInfo.feature_cols.includes(name)) return;
    const range = ranges[name];
    const min = 0;
    const max = name === "Moisture" ? 30 : 5000;
    physical.insertAdjacentHTML("beforeend", `
      <div class="physical-field"><label for="physical-${name}">${name === "Moisture" ? "Moisture %" : "Altitude mdpl"}</label>
      <input id="physical-${name}" data-feature="${name}" type="number" value="${range.median}" step="${name === "Moisture" ? "0.1" : "1"}" min="${min}" max="${max}"></div>`);
  });

  document.querySelectorAll(".slider-field input").forEach(input => {
    input.addEventListener("input", event => {
      const feature = event.target.dataset.feature;
      const pair = document.querySelectorAll(`[data-feature="${CSS.escape(feature)}"]`);
      pair.forEach(item => item.value = event.target.value);
      updateRadar();
    });
  });
  setPreset("median");
  updateRadar();
}

function getFormValues() {
  const values = {};
  document.querySelectorAll("[data-feature]").forEach(input => {
    if (!values[input.dataset.feature]) values[input.dataset.feature] = Number(input.value);
  });
  return values;
}

function setPreset(kind) {
  let profile;
  if (kind === 0) profile = modelInfo.cluster_profiles_raw["0"];
  else if (kind === 1) profile = modelInfo.cluster_profiles_raw["1"];
  else profile = modelInfo.feature_ranges;
  document.querySelectorAll("[data-feature]").forEach(input => {
    const name = input.dataset.feature;
    let value;
    if (kind === "median") value = profile[name]?.median ?? modelInfo.feature_ranges[name]?.median;
    else value = profile[name];
    if (value !== undefined) input.value = Number(value).toFixed(name === "Altitude" ? 0 : 2);
  });
  updateRadar();
}

document.addEventListener("click", event => {
  if (event.target.matches("[data-preset]")) setPreset(Number(event.target.dataset.preset));
});
document.getElementById("resetMedian")?.addEventListener("click", () => setPreset("median"));

function updateRadar() {
  if (!modelInfo) return;
  const labels = modelInfo.active_sensory_cols;
  const values = labels.map(name => getFormValues()[name] ?? modelInfo.feature_ranges[name].median);
  if (radarChart) radarChart.destroy();
  radarChart = new Chart(document.getElementById("radarChart"), {
    type:"radar",
    data:{labels,datasets:[{label:"Input Cupping",data:values,backgroundColor:"rgba(212,163,115,.16)",borderColor:chartColors.crema,pointBackgroundColor:chartColors.crema}]},
    options:{responsive:true,maintainAspectRatio:false,scales:{r:{min:0,max:10,ticks:{stepSize:2,color:chartColors.oat},grid:{color:chartColors.border},angleLines:{color:chartColors.border},pointLabels:{color:chartColors.milk}}},plugins:{legend:{display:false}}}
  });
}

async function predictOne() {
  try {
    const response = await fetch("/api/predict",{method:"POST",headers:{ "Content-Type":"application/json"},body:JSON.stringify(getFormValues())});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediksi gagal.");
    const cluster = data.cluster;
    const maxDistance = Math.max(...data.distances.map(item => item.distance), 1);
    document.querySelector(".empty-result")?.setAttribute("hidden","");
    document.getElementById("predictionResult").hidden = false;
    document.getElementById("predictionResult").innerHTML = `
      <span class="segment-badge cluster-${cluster}">CLUSTER ${cluster}</span>
      <h3 style="margin:10px 0 4px">${data.label}</h3>
      <div style="color:${cluster === 0 ? chartColors.sage : chartColors.amber};font-family:'JetBrains Mono';font-size:12px">PC1 ${data.pca.pc1} · PC2 ${data.pca.pc2}</div>
      ${data.distances.map(item => `
        <div class="distance-row"><header><span>Centroid Cluster ${item.cluster}</span><strong>${item.distance.toFixed(4)}</strong></header>
        <div class="distance-track"><span style="width:${Math.max(6,100-item.distance/maxDistance*100)}%"></span></div></div>`).join("")}
      <div class="recommendation-box"><strong>Strategi & Sangrai</strong><p>${data.recommendation}</p></div>`;
    updatePcaPin(data.pca);
  } catch (error) {
    toast(error.message);
  }
}
document.getElementById("predictOne")?.addEventListener("click", predictOne);

function buildPcaChart() {
  if (pcaChart) pcaChart.destroy();
  const points = modelInfo.pca_sample_points || [];
  pcaChart = new Chart(document.getElementById("pcaChart"), {
    type:"scatter",
    data:{datasets:[
      {label:"Cluster 0",data:points.filter(p=>p.cluster===0).map(p=>({x:p.pc1,y:p.pc2})),backgroundColor:"rgba(127,166,130,.75)",pointRadius:3},
      {label:"Cluster 1",data:points.filter(p=>p.cluster===1).map(p=>({x:p.pc1,y:p.pc2})),backgroundColor:"rgba(212,139,75,.75)",pointRadius:3},
      {label:"Centroid",data:(modelInfo.pca_centroids||[]).map(p=>({x:p.pc1,y:p.pc2})),backgroundColor:chartColors.milk,borderColor:"#140E0A",borderWidth:2,pointRadius:8,pointStyle:"crossRot"},
    ]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom"}},scales:{x:{title:{display:true,text:"PC1"}},y:{title:{display:true,text:"PC2"}}}}
  });
}

function updatePcaPin(pca) {
  if (!pcaChart) return;
  pcaChart.data.datasets = pcaChart.data.datasets.filter(dataset => dataset.label !== "Input User");
  pcaChart.data.datasets.push({label:"Input User",data:[{x:pca.pc1,y:pca.pc2}],backgroundColor:"#FFF3E0",borderColor:"#140E0A",borderWidth:3,pointRadius:9,pointStyle:"circle"});
  pcaChart.update();
}

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("csvFile");
document.getElementById("chooseCsv")?.addEventListener("click", () => fileInput.click());
fileInput?.addEventListener("change", () => uploadCsv(fileInput.files[0]));
["dragenter","dragover"].forEach(type => dropZone.addEventListener(type,event=>{event.preventDefault();dropZone.classList.add("dragover");}));
["dragleave","drop"].forEach(type => dropZone.addEventListener(type,event=>{event.preventDefault();dropZone.classList.remove("dragover");}));
dropZone.addEventListener("drop",event=>{
  event.preventDefault();
  const file=event.dataTransfer.files[0];
  if(file) uploadCsv(file);
});

async function uploadCsv(file) {
  if (!file) return;
  selectedBatchFile = file;
  await submitBatch(file, {});
}

async function submitBatch(file, columnMapping) {
  const form = new FormData();
  form.append("file",file);
  form.append("column_mapping",JSON.stringify(columnMapping));
  try {
    const response = await fetch("/api/predict-batch",{method:"POST",body:form});
    const data = await response.json();
    if (response.status === 422 && data.missing_features) {
      showColumnMapping(data);
      toast(data.error || "Pilih kolom untuk fitur yang belum terdeteksi.");
      return;
    }
    if (!response.ok) { toast(data.error || "Upload gagal."); return; }
    document.getElementById("mappingPanel").hidden = true;
    batchRows = data.rows;
    renderBatch(data);
    toast(`${data.row_count} baris berhasil diprediksi.`);
  } catch (error) {
    toast(`Gagal memproses CSV: ${error.message}`);
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
  })[character]);
}

function showColumnMapping(data) {
  const panel = document.getElementById("mappingPanel");
  panel.hidden = false;
  panel.dataset.detected = JSON.stringify(data.detected_mapping || {});
  const options = data.available_columns.map(column =>
    `<option value="${escapeHtml(column)}">${escapeHtml(column)}</option>`
  ).join("");
  panel.innerHTML = `
    <div class="panel-head"><div><span class="step">!</span><h3>Petakan Kolom CSV</h3></div></div>
    <p class="mapping-intro">Beberapa fitur belum terdeteksi otomatis. Pilih kolom sumber yang sesuai.</p>
    <div class="mapping-fields">${data.missing_features.map(feature => `
      <label>${escapeHtml(feature)}
        <select data-map-feature="${escapeHtml(feature)}">
          <option value="">Pilih kolom...</option>${options}
        </select>
      </label>`).join("")}</div>
    <button class="btn-primary-wide" id="runMappedPrediction">Jalankan Prediksi dengan Mapping Ini</button>`;
  document.getElementById("runMappedPrediction").addEventListener("click", async () => {
    const mapping = JSON.parse(panel.dataset.detected || "{}");
    let incomplete = false;
    panel.querySelectorAll("[data-map-feature]").forEach(select => {
      if (!select.value) incomplete = true;
      else mapping[select.dataset.mapFeature] = select.value;
    });
    if (incomplete) {
      toast("Pilih kolom untuk setiap fitur yang belum terpetakan.");
      return;
    }
    await submitBatch(selectedBatchFile, mapping);
  });
}

function renderBatch(data) {
  document.getElementById("batchTablePanel").hidden=false;
  const note = document.getElementById("preprocessingNote");
  const summary = data.preprocessing_summary;
  const mappingText = Object.entries(summary.detected_mapping)
    .map(([feature,column]) => `${feature} ← ${column}`).join(" · ");
  const auditNotes = [];
  if (data.row_warnings) auditNotes.push(`${data.row_warnings} baris di luar rentang data training (ekstrapolasi)`);
  if (data.imputed_cells) auditNotes.push(`${data.imputed_cells} sel kosong/anomali diimputasi median`);
  if (data.outlier_altitude_handled) auditNotes.push(`${data.outlier_altitude_handled} baris Altitude outlier ditangani otomatis`);
  if (summary.moisture_decimal_normalized) {
    auditNotes.push(`${summary.moisture_decimal_normalized} nilai Moisture rasio dikonversi ke persen`);
  }
  note.classList.toggle("batch-warning", Boolean(
    data.row_warnings || data.imputed_cells || data.outlier_altitude_handled
  ));
  note.hidden = false;
  note.innerHTML = `<strong>Prediksi selesai</strong> — ${escapeHtml(auditNotes.join(", ") || "tidak ada ekstrapolasi atau imputasi.")}<br>
    <strong>Pemetaan kolom:</strong> ${escapeHtml(mappingText)}`;
  const kpis=document.getElementById("batchKpis");
  kpis.innerHTML=`<div><span>Baris</span><strong>${data.row_count}</strong></div><div><span>Cluster 0</span><strong>${data.distribution["0"]||0}</strong></div><div><span>Cluster 1</span><strong>${data.distribution["1"]||0}</strong></div>`;
  if (batchChart) batchChart.destroy();
  batchChart=new Chart(document.getElementById("batchChart"),{type:"doughnut",data:{labels:["Cluster 0","Cluster 1"],datasets:[{data:[data.distribution["0"]||0,data.distribution["1"]||0],backgroundColor:[chartColors.sage,chartColors.amber],borderWidth:0}]},options:{cutout:"65%",maintainAspectRatio:false,plugins:{legend:{position:"right"}}}});
  renderBatchTable(batchRows);
}

function renderBatchTable(rows) {
  if (!rows.length) return;
  const columns=Object.keys(rows[0]);
  document.getElementById("batchHead").innerHTML=`<tr>${columns.map(column=>`<th>${escapeHtml(column)}</th>`).join("")}</tr>`;
  document.getElementById("batchBody").innerHTML=rows.map(row=>`<tr>${columns.map(column=>{
    if(column==="Cluster") return `<td><span class="segment-badge cluster-${row[column]}">${escapeHtml(row[column])}</span></td>`;
    if(typeof row[column]==="number") return `<td class="num">${row[column].toFixed(4)}</td>`;
    return `<td>${escapeHtml(row[column] ?? "")}</td>`;
  }).join("")}</tr>`).join("");
}

document.getElementById("tableSearch")?.addEventListener("input",event=>{
  const term=event.target.value.toLowerCase();
  renderBatchTable(batchRows.filter(row=>Object.values(row).some(value=>String(value).toLowerCase().includes(term))));
});

document.getElementById("downloadBatch")?.addEventListener("click",()=>{
  if(!batchRows.length) return;
  const columns=Object.keys(batchRows[0]);
  const csv=[columns.join(","),...batchRows.map(row=>columns.map(column=>`"${String(row[column]).replaceAll('"','""')}"`).join(","))].join("\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  const anchor=document.createElement("a");anchor.href=url;anchor.download="coffee_batch_prediction.csv";anchor.click();URL.revokeObjectURL(url);
});

function buildProfiles() {
  const cards=document.getElementById("clusterCards");
  cards.innerHTML=Object.entries(modelInfo.cluster_labels).map(([key,label])=>{
    const count=modelInfo.cluster_counts[key]||0;
    const total=modelInfo.n_samples||Object.values(modelInfo.cluster_counts).reduce((a,b)=>a+b,0);
    const profile=modelInfo.cluster_profiles_raw[key]||{};
    return `<article class="cluster-card cluster-${key}">
      <span class="eyebrow">CLUSTER ${key}</span><h3>${label}</h3>
      <span class="count">${count} sampel · ${(count*100/total).toFixed(1)}%</span>
      <p>${modelInfo.cluster_recommendations[key]||""}</p>
      <div class="profile-facts"><div><small>Avg Aroma</small><strong>${profile.Aroma?.toFixed?.(2)||"—"}</strong></div><div><small>Avg Moisture</small><strong>${profile.Moisture?.toFixed?.(3)||"—"}%</strong></div><div><small>Avg Altitude</small><strong>${profile.Altitude?.toFixed?.(0)||"—"} m</strong></div></div>
    </article>`;
  }).join("");

  const labels=modelInfo.feature_cols;
  const colors=[chartColors.sage,chartColors.amber];
  if(snakeChart)snakeChart.destroy();
  snakeChart=new Chart(document.getElementById("snakeChart"),{type:"line",data:{labels,datasets:Object.entries(modelInfo.cluster_profiles_scaled).map(([key,profile],index)=>({label:`Cluster ${key}`,data:labels.map(name=>profile[name]||0),borderColor:colors[index]||chartColors.terracotta,backgroundColor:"transparent",tension:.25}))},options:{responsive:true,maintainAspectRatio:false,scales:{y:{grid:{color:chartColors.border}}}}});

  const sensory=modelInfo.active_sensory_cols;
  const physical=["Moisture","Altitude"].filter(name=>labels.includes(name));
  if(barChart)barChart.destroy();
  barChart=new Chart(document.getElementById("barChart"),{type:"bar",data:{labels:sensory,datasets:Object.entries(modelInfo.cluster_profiles_raw).map(([key,profile],index)=>({label:`Cluster ${key}`,data:sensory.map(name=>profile[name]||0),backgroundColor:colors[index]||chartColors.terracotta}))},options:{responsive:true,maintainAspectRatio:false,scales:{y:{beginAtZero:false,grid:{color:chartColors.border}}}}});

  const table=document.getElementById("profileTable");
  table.innerHTML=`<thead><tr><th>Fitur</th>${Object.keys(modelInfo.cluster_profiles_raw).map(key=>`<th>Cluster ${key} Rata-rata</th>`).join("")}${Object.keys(modelInfo.cluster_profiles_scaled).map(key=>`<th>Cluster ${key} Z</th>`).join("")}</tr></thead><tbody>${labels.map(name=>`<tr><td>${name}</td>${Object.keys(modelInfo.cluster_profiles_raw).map(key=>`<td class="num">${modelInfo.cluster_profiles_raw[key][name]?.toFixed?.(3)||"—"}</td>`).join("")}${Object.keys(modelInfo.cluster_profiles_scaled).map(key=>`<td class="num">${modelInfo.cluster_profiles_scaled[key][name]?.toFixed?.(3)||"—"}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function buildMethodology() {
  document.getElementById("droppedNames").textContent=modelInfo.dropped_features.join(", ");
  document.getElementById("optimalKText").textContent=modelInfo.optimal_k;
  const wcss=Object.entries(modelInfo.wcss_curve||{});
  if(elbowChart)elbowChart.destroy();
  elbowChart=new Chart(document.getElementById("elbowChart"),{type:"line",data:{labels:wcss.map(([k])=>k),datasets:[{label:"WCSS",data:wcss.map(([,v])=>v),borderColor:chartColors.crema,backgroundColor:"rgba(212,163,115,.12)",fill:true,tension:.25}]},options:{responsive:true,maintainAspectRatio:false}});
  const sil=Object.entries(modelInfo.silhouette_curve||{});
  if(silhouetteChart)silhouetteChart.destroy();
  silhouetteChart=new Chart(document.getElementById("silhouetteChart"),{type:"line",data:{labels:sil.map(([k])=>k),datasets:[{label:"Silhouette",data:sil.map(([,v])=>v),borderColor:chartColors.sage,backgroundColor:"rgba(127,166,130,.12)",fill:true,tension:.25}]},options:{responsive:true,maintainAspectRatio:false}});

  const table=document.getElementById("loadingsTable");
  const rows=modelInfo.pca_loadings||[];
  table.innerHTML=`<thead><tr><th>Fitur</th><th>PC1 Loading</th><th>PC2 Loading</th></tr></thead><tbody>${rows.map(row=>`<tr><td>${row.feature}</td><td class="num">${row.pc1?.toFixed?.(4)||"—"}</td><td class="num">${row.pc2?.toFixed?.(4)||"—"}</td></tr>`).join("")}</tbody>`;
}

document.querySelectorAll(".artifact-card").forEach(card=>card.addEventListener("click",()=>{
  document.getElementById("lightbox").hidden=false;
  document.getElementById("lightboxImage").src=card.dataset.src;
}));
document.getElementById("closeLightbox")?.addEventListener("click",()=>document.getElementById("lightbox").hidden=true);
document.getElementById("lightbox")?.addEventListener("click",event=>{if(event.target.id==="lightbox") event.currentTarget.hidden=true;});

fetchModelInfo().catch(error=>toast(error.message));
