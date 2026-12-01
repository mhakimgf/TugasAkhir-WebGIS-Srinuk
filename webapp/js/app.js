async function initSrinukGIS() {
  let PAYLOAD;
  try {
    const res = await fetch("./data/srinuk_payload.json");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} saat memuat srinuk_payload.json`);
    }
    PAYLOAD = await res.json();
  } catch (err) {
    const banner = document.createElement("div");
    banner.style.cssText =
      "position:fixed;inset:0;z-index:9999;background:rgba(9,13,22,0.95);color:#F8FAFC;display:flex;align-items:center;justify-content:center;padding:24px;font-family:sans-serif;";
    banner.innerHTML =
      '<div style="max-width:520px;background:#0F172A;border:1px solid #334155;border-radius:12px;padding:20px;line-height:1.6;">' +
      '<h2 style="margin:0 0 8px;color:#10B981;font-size:16px;">Gagal Memuat Data WebGIS</h2>' +
      '<p style="margin:0 0 10px;color:#94A3B8;font-size:13px;">Browser memblokir <code>fetch()</code> jika <code>webapp/index.html</code> dibuka langsung lewat protokol <code>file://</code>.</p>' +
      '<p style="margin:0;color:#E2E8F0;font-size:13px;">Jalankan server lokal (<code>python -m http.server 8000</code> lalu buka <code>http://localhost:8000/webapp/</code>) atau buka versi mandiri offline di <code>../outputs/webgis_srinuk_klaten.html</code>.</p>' +
      '</div>';
    document.body.appendChild(banner);
    console.error(err);
    return;
  }

  let activeYear = PAYLOAD.default_year;
        let activeCid = PAYLOAD.default_cid;
        let activeKec = "Delanggu";
        let layerVisibility = { srinuk: true, inpari: true, nonsawah: true, gadm: true };

        // -----------------------------------------------------------------------
        // 1. INISIALISASI PETA LEAFLET.JS
        // -----------------------------------------------------------------------
        const map = L.map("map", { zoomControl: false, preferCanvas: true });
        const basemaps = {
          hybrid: L.tileLayer("https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", { attribution: "© Google Satellite Hybrid", maxZoom: 20 }),
          roadmap: L.tileLayer("https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}", { attribution: "© Google Roadmap", maxZoom: 20 }),
          dark: L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", { attribution: "© CartoDB Dark Matter", maxZoom: 19 }),
        };
        let currentBasemap = basemaps.hybrid.addTo(map);
        map.fitBounds(PAYLOAD.delanggu_bounds, { padding: [24, 24] });

        const gadmLayerGroup = L.layerGroup().addTo(map);
        const clusterLayerGroup = L.layerGroup().addTo(map);
        const layerByCid = new Map();

        function renderGadmBoundaries() {
          gadmLayerGroup.clearLayers();
          if (!layerVisibility.gadm || !PAYLOAD.gadm_klaten.features.length) return;
          L.geoJSON(PAYLOAD.gadm_klaten, {
            style: function (f) {
              const isSel = f.properties.name === activeKec;
              return {
                color: isSel ? "#38BDF8" : "#475569",
                weight: isSel ? 2.2 : 0.8,
                dashArray: isSel ? null : "4 3",
                fillColor: isSel ? "#38BDF8" : "transparent",
                fillOpacity: isSel ? 0.06 : 0,
                interactive: false,
              };
            }
          }).addTo(gadmLayerGroup);
        }

        function styleCluster(cid) {
          const yClusters = PAYLOAD.years_data[String(activeYear)].clusters;
          const rec = yClusters[String(cid)];
          const code = rec ? rec[0] : 0;
          const isSel = cid === activeCid;
          if (code === 2 && !layerVisibility.srinuk) return { opacity: 0, fillOpacity: 0, interactive: false };
          if (code === 1 && !layerVisibility.inpari) return { opacity: 0, fillOpacity: 0, interactive: false };
          if (code === 0 && !layerVisibility.nonsawah) return { opacity: 0, fillOpacity: 0, interactive: false };

          let fillColor = "#64748B", color = "#94A3B8", fillOpacity = 0.25, weight = 0.4;
          if (code === 2) { fillColor = "#10B981"; color = "#34D399"; fillOpacity = 0.62; weight = 1.0; }
          else if (code === 1) { fillColor = "#F59E0B"; color = "#FBBF24"; fillOpacity = 0.44; weight = 0.7; }

          if (isSel) { color = "#F8FAFC"; weight = 2.6; fillOpacity = Math.min(0.85, fillOpacity + 0.2); }
          return { fillColor, color, weight, opacity: 0.9, fillOpacity };
        }

        function buildClusterPopupHtml(cid, props) {
          const rec = PAYLOAD.years_data[String(activeYear)].clusters[String(cid)];
          if (!rec) return "";
          const [code, pmax, amp, dSr, dIn] = rec;
          const label = code === 2 ? "Rojolele Srinuk" : (code === 1 ? "Inpari 32" : "Non-Sawah");
          const color = code === 2 ? "#10B981" : (code === 1 ? "#F59E0B" : "#94A3B8");
          const prod = parseFloat(document.getElementById("sim-prod-slider").value);
          const rend = parseFloat(document.getElementById("sim-rendemen-slider").value) / 100.0;
          const gkg = code === 2 ? props.ha * prod : (code === 1 ? props.ha * PAYLOAD.agronomy.inpari_yield : 0);
          const beras = code === 2 ? gkg * rend : (code === 1 ? gkg * PAYLOAD.agronomy.inpari_rendemen : 0);
          return `
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:12px;width:230px;">
              <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1E293B;padding-bottom:5px;margin-bottom:6px;">
                <b style="font-family:'JetBrains Mono',monospace;">Klaster #${cid}</b>
                <span style="font-size:10px;padding:1px 6px;border-radius:4px;background:rgba(255,255,255,0.08);color:${color};font-weight:700;">${label}</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr auto;row-gap:3px;font-size:11px;color:#94A3B8;">
                <span>Luas:</span><b style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">${props.ha.toFixed(2)} Ha</b>
                <span>Puncak / Amp EVI:</span><b style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">${pmax} / ${amp}</b>
                ${code !== 0 ? `<span>DTW Srinuk / Inpari:</span><b style="color:#38BDF8;font-family:'JetBrains Mono',monospace;">${dSr} / ${dIn}</b>
                <span>Est. Gabah / Beras:</span><b style="color:#10B981;font-family:'JetBrains Mono',monospace;">${gkg.toFixed(1)}t / ${beras.toFixed(1)}t</b>` : ""}
              </div>
            </div>`;
        }

        const geoLayer = L.geoJSON(PAYLOAD.clusters_geojson, {
          style: function (f) { return styleCluster(f.properties.id); },
          onEachFeature: function (feature, layer) {
            const cid = feature.properties.id;
            layerByCid.set(cid, layer);
            layer.on("click", function () {
              selectCluster(cid, true);
            });
          }
        }).addTo(clusterLayerGroup);

        // -----------------------------------------------------------------------
        // 2. CHART.JS: KURVA FENOLOGI EVI & PERKEMBANGAN MULTI-TAHUN
        // -----------------------------------------------------------------------
        const eviChartCtx = document.getElementById("chart-evi-curve").getContext("2d");
        const eviChart = new Chart(eviChartCtx, {
          type: "line",
          data: {
            labels: PAYLOAD.ref_curves.labels,
            datasets: [
              { label: "Klaster Terpilih", data: [], borderColor: "#10B981", backgroundColor: "rgba(16,185,129,0.14)", borderWidth: 2.5, tension: 0.32, fill: true, pointRadius: 3.5, pointBackgroundColor: "#10B981" },
              { label: "Ref. Srinuk", data: PAYLOAD.ref_curves.srinuk, borderColor: "#34D399", borderWidth: 1.3, borderDash: [4, 4], tension: 0.32, pointRadius: 0 },
              { label: "Ref. Inpari 32", data: PAYLOAD.ref_curves.inpari, borderColor: "#F59E0B", borderWidth: 1.3, borderDash: [4, 4], tension: 0.32, pointRadius: 0 },
            ]
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
              legend: { labels: { color: "#94A3B8", boxWidth: 10, font: { size: 10, family: "Plus Jakarta Sans" } } }
            },
            scales: {
              x: { ticks: { color: "#94A3B8", font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } },
              y: { min: 0, max: 1.0, ticks: { color: "#94A3B8", stepSize: 0.25, font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } }
            }
          }
        });

        const myChartCtx = document.getElementById("chart-multiyear").getContext("2d");
        const multiyearChart = new Chart(myChartCtx, {
          data: {
            labels: PAYLOAD.years_list.map(String),
            datasets: [
              { type: "bar", label: "Luas Srinuk (Ha)", data: [], backgroundColor: [], borderRadius: 4, yAxisID: "y" },
              { type: "line", label: "Est. GKG (Ton)", data: [], borderColor: "#38BDF8", backgroundColor: "#38BDF8", borderWidth: 2, tension: 0.25, pointRadius: 3, yAxisID: "y1" }
            ]
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            onClick: function (_, elements) {
              if (elements && elements.length > 0) {
                const yr = PAYLOAD.years_list[elements[0].index];
                setActiveYear(yr);
              }
            },
            plugins: { legend: { labels: { color: "#94A3B8", boxWidth: 10, font: { size: 10 } } } },
            scales: {
              x: { ticks: { color: "#94A3B8", font: { size: 10, family: "JetBrains Mono" } }, grid: { display: false } },
              y: { position: "left", ticks: { color: "#10B981", font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } },
              y1: { position: "right", ticks: { color: "#38BDF8", font: { size: 9, family: "JetBrains Mono" } }, grid: { display: false } }
            }
          }
        });

        // -----------------------------------------------------------------------
        // 3. FUNGSI PEMBARUAN UI, KLASTER, SIMULATOR, & TAHUN
        // -----------------------------------------------------------------------
        function fmtID(val, dec = 1) {
          return Number(val).toLocaleString("id-ID", { minimumFractionDigits: dec, maximumFractionDigits: dec });
        }

        function updateClusterPanel(cid) {
          const layer = layerByCid.get(cid);
          const props = layer ? layer.feature.properties : { id: cid, ha: 0, m2: 0 };
          const rec = PAYLOAD.years_data[String(activeYear)].clusters[String(cid)];
          if (!rec) return;
          const [code, pmax, amp, dSr, dIn, evi8] = rec;

          const label = code === 2 ? "Rojolele Srinuk" : (code === 1 ? "Inpari 32" : "Non-Sawah");
          const color = code === 2 ? "#10B981" : (code === 1 ? "#F59E0B" : "#94A3B8");
          const badgeCls = code === 2 ? "bg-primary/15 text-primary" : (code === 1 ? "bg-secondary/15 text-secondary" : "bg-slate-600/30 text-slate-300");

          document.getElementById("curve-cluster-id").textContent = "Klaster #" + cid;
          document.getElementById("curve-peak-evi").textContent = "Puncak: " + fmtID(pmax, 3);
          const cBadge = document.getElementById("curve-class-badge");
          cBadge.textContent = label;
          cBadge.className = "px-2 py-0.5 rounded font-mono text-[10px] font-semibold " + badgeCls;

          eviChart.data.datasets[0].data = evi8;
          eviChart.data.datasets[0].borderColor = color;
          eviChart.data.datasets[0].pointBackgroundColor = color;
          eviChart.data.datasets[0].backgroundColor = code === 2 ? "rgba(16,185,129,0.16)" : (code === 1 ? "rgba(245,158,11,0.14)" : "rgba(100,116,139,0.14)");
          eviChart.update("none");

          // Tab Detail Klaster
          document.getElementById("det-cid").textContent = "#" + cid;
          const dBadge = document.getElementById("det-badge");
          dBadge.textContent = label;
          dBadge.className = "px-2 py-0.5 rounded font-mono text-[11px] font-semibold " + badgeCls;
          document.getElementById("det-area").textContent = fmtID(props.ha, 2) + " Ha (" + fmtID(props.m2, 0) + " m²)";
          document.getElementById("det-evi").textContent = fmtID(pmax, 3) + " / " + fmtID(amp, 3);
          document.getElementById("det-dtw").textContent = code === 0 ? "Non-Sawah" : (dSr + " vs " + dIn);

          const prod = parseFloat(document.getElementById("sim-prod-slider").value);
          const rend = parseFloat(document.getElementById("sim-rendemen-slider").value) / 100.0;
          const gkgP = code === 2 ? props.ha * prod : (code === 1 ? props.ha * PAYLOAD.agronomy.inpari_yield : 0);
          const berP = code === 2 ? gkgP * rend : (code === 1 ? gkgP * PAYLOAD.agronomy.inpari_rendemen : 0);
          document.getElementById("det-yield").textContent = code === 0 ? "-" : (fmtID(gkgP, 2) + "t / " + fmtID(berP, 2) + "t");

          const chips = document.getElementById("det-history-chips");
          chips.innerHTML = "";
          PAYLOAD.years_list.forEach(function (yr) {
            const yRec = PAYLOAD.years_data[String(yr)].clusters[String(cid)];
            const yCode = yRec ? yRec[0] : 0;
            const yLbl = yCode === 2 ? "Srinuk" : (yCode === 1 ? "Inpari 32" : "Non-Sawah");
            const dot = yCode === 2 ? "bg-primary" : (yCode === 1 ? "bg-secondary" : "bg-non-sawah-slate");
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "flex items-center justify-between px-2.5 py-1.5 rounded bg-ground border " + (yr === activeYear ? "border-primary" : "border-outline hover:border-outline-subtle");
            btn.innerHTML = `<span class="font-mono font-semibold">${yr}</span><span class="flex items-center gap-1.5 text-[10px]"><span class="w-2 h-2 rounded-full ${dot}"></span>${yLbl}</span>`;
            btn.onclick = function () { setActiveYear(yr); };
            chips.appendChild(btn);
          });
        }

        function selectCluster(cid, openPopup) {
          activeCid = cid;
          geoLayer.setStyle(function (f) { return styleCluster(f.properties.id); });
          updateClusterPanel(cid);
          const layer = layerByCid.get(cid);
          if (layer && openPopup) {
            layer.bindPopup(buildClusterPopupHtml(cid, layer.feature.properties)).openPopup();
          }
        }

        function updateSimulatorAndCharts() {
          const s = PAYLOAD.years_data[String(activeYear)].summary;
          const prod = parseFloat(document.getElementById("sim-prod-slider").value);
          const rendPct = parseFloat(document.getElementById("sim-rendemen-slider").value);
          const rend = rendPct / 100.0;
          const mode = document.getElementById("sim-unit-select").value;

          document.getElementById("sim-prod-val").textContent = fmtID(prod, 1) + " Ton/Ha";
          document.getElementById("sim-rendemen-val").textContent = rendPct + "%";
          document.getElementById("sim-year-pill").textContent = activeYear + " MK";

          const gkgSr = s.srinuk_ha * prod;
          const berSr = gkgSr * rend;
          const valM = (berSr * 1000 * PAYLOAD.agronomy.srinuk_price) / 1e9;

          if (mode === "ha") {
            document.getElementById("sim-gkg-label").textContent = "Est. GKG (" + fmtID(s.srinuk_ha, 1) + " Ha)";
            document.getElementById("sim-gkg-out").textContent = fmtID(gkgSr, 1) + " Ton";
            document.getElementById("sim-beras-out").textContent = fmtID(berSr, 1) + " Ton";
          } else {
            const gkgTot = gkgSr + s.gkg_inpari;
            const berTot = berSr + s.beras_inpari;
            document.getElementById("sim-gkg-label").textContent = "Total Sawah (" + fmtID(s.sawah_ha, 1) + " Ha)";
            document.getElementById("sim-gkg-out").textContent = fmtID(gkgTot, 1) + " Ton";
            document.getElementById("sim-beras-out").textContent = fmtID(berTot, 1) + " Ton";
          }
          document.getElementById("sim-ekonomi-out").textContent = "Rp " + fmtID(valM, 2) + " Miliar";

          // Update multi-year chart dynamically with slider productivity
          multiyearChart.data.datasets[0].data = PAYLOAD.years_list.map(y => PAYLOAD.years_data[String(y)].summary.srinuk_ha);
          multiyearChart.data.datasets[0].backgroundColor = PAYLOAD.years_list.map(y => y === activeYear ? "#10B981" : "rgba(16,185,129,0.38)");
          multiyearChart.data.datasets[1].data = PAYLOAD.years_list.map(y => Number((PAYLOAD.years_data[String(y)].summary.srinuk_ha * prod).toFixed(1)));
          multiyearChart.update("none");

          // Update Riwayat table
          const tbody = document.getElementById("history-table-body");
          tbody.innerHTML = "";
          PAYLOAD.years_list.forEach(function (yr) {
            const ys = PAYLOAD.years_data[String(yr)].summary;
            const gkgY = ys.srinuk_ha * prod;
            const berY = gkgY * rend;
            const tr = document.createElement("tr");
            tr.className = "cursor-pointer transition-colors " + (yr === activeYear ? "bg-primary/15 text-on-surface" : "hover:bg-surface-container-high/50 text-on-surface-variant");
            tr.innerHTML = `<td class="py-1.5 font-semibold text-on-surface">${yr}</td><td class="py-1.5 text-right text-primary">${fmtID(ys.srinuk_ha, 1)} Ha</td><td class="py-1.5 text-right">${fmtID(gkgY, 0)}t</td><td class="py-1.5 text-right text-tertiary">${fmtID(berY, 0)}t</td>`;
            tr.onclick = function () { setActiveYear(yr); };
            tbody.appendChild(tr);
          });
        }

        function setActiveYear(yr) {
          activeYear = Number(yr);
          document.getElementById("dl-year-label").textContent = String(activeYear);
          document.getElementById("legend-year-badge").textContent = activeYear + " MK";

          const s = PAYLOAD.years_data[String(activeYear)].summary;
          document.getElementById("leg-srinuk-stat").textContent = s.srinuk_n + " • " + fmtID(s.srinuk_ha, 1) + " Ha";
          document.getElementById("leg-inpari-stat").textContent = s.inpari_n + " • " + fmtID(s.inpari_ha, 1) + " Ha";
          document.getElementById("leg-nonsawah-stat").textContent = s.nonsawah_n + " • " + fmtID(s.nonsawah_ha, 1) + " Ha";

          document.querySelectorAll(".quick-yr-btn").forEach(function (b) {
            const by = Number(b.dataset.year);
            b.className = "quick-yr-btn px-3 py-1 rounded-full font-mono text-[12px] tracking-tight transition-all duration-150 cursor-pointer " +
              (by === activeYear
                ? "bg-primary text-[#090D16] font-bold shadow-[0_0_14px_rgba(16,185,129,0.45)]"
                : "text-on-surface-variant font-medium hover:text-on-surface hover:bg-surface-container-high/70");
          });

          geoLayer.setStyle(function (f) { return styleCluster(f.properties.id); });
          updateSimulatorAndCharts();
          updateClusterPanel(activeCid);
        }

        // -----------------------------------------------------------------------
        // 4. DROPDOWN GADM 26 KECAMATAN KABUPATEN KLATEN
        // -----------------------------------------------------------------------
        const TOTAL_CLUSTERS_FMT = PAYLOAD.clusters_geojson.features.length.toLocaleString("id-ID");
        document.getElementById("notice-cluster-count").textContent = TOTAL_CLUSTERS_FMT;
        document.getElementById("modal-cluster-count").textContent = TOTAL_CLUSTERS_FMT + " klaster superpixel";
        if (PAYLOAD.snic_params) {
          document.getElementById("modal-snic-params").innerHTML = `<i>size</i>=${PAYLOAD.snic_params.size}, <i>compactness</i>=${PAYLOAD.snic_params.compactness}`;
        }
        const agroRow = PAYLOAD.model_benchmark.find(m => m.model.includes("Agro-Phenological"));
        if (agroRow) {
          document.getElementById("header-acc-badge").textContent = "Agro-TWDTW • " + fmtID(agroRow.acc, 2) + "%";
        }

        function selectKecamatan(name) {
          activeKec = name;
          const feat = PAYLOAD.gadm_klaten.features.find(f => f.properties.name === name);
          document.getElementById("kec-active-name").textContent = name;
          const badge = document.getElementById("kec-active-badge");
          const notice = document.getElementById("gadm-notice-banner");

          if (name === "Delanggu") {
            badge.textContent = TOTAL_CLUSTERS_FMT + " Klaster";
            badge.className = "px-1.5 py-0.5 rounded bg-primary/20 text-primary font-mono text-[9px] font-semibold";
            notice.classList.add("hidden");
            if (!map.hasLayer(clusterLayerGroup)) clusterLayerGroup.addTo(map);
            map.fitBounds(PAYLOAD.delanggu_bounds, { padding: [24, 24] });
          } else {
            badge.textContent = name === "Tulung" ? "Sentra GADM" : "Batas GADM";
            badge.className = "px-1.5 py-0.5 rounded bg-secondary/20 text-secondary font-mono text-[9px] font-semibold";
            document.getElementById("notice-kec-name").textContent = "Kec. " + name;
            document.getElementById("notice-kec-ha").textContent = feat ? fmtID(feat.properties.area_ha, 1) : "-";
            notice.classList.remove("hidden");
            if (map.hasLayer(clusterLayerGroup)) map.removeLayer(clusterLayerGroup);
            if (feat) {
              const b = L.geoJSON(feat).getBounds();
              map.fitBounds(b, { padding: [30, 30] });
            }
          }
          renderGadmBoundaries();
          document.getElementById("kec-dropdown-menu").classList.add("hidden");
        }

        function populateKecDropdown(filterText = "") {
          const container = document.getElementById("kec-list-container");
          container.innerHTML = "";
          const q = filterText.trim().toLowerCase();
          PAYLOAD.gadm_klaten.features
            .filter(f => !q || f.properties.name.toLowerCase().includes(q))
            .forEach(function (f) {
              const p = f.properties;
              const btn = document.createElement("button");
              btn.type = "button";
              btn.className = "w-full text-left px-3 py-2 flex items-center justify-between hover:bg-surface-container-high transition-colors";
              const statusTag = p.name === "Delanggu"
                ? `<span class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-primary/20 text-primary">Aktif • ${TOTAL_CLUSTERS_FMT}</span>`
                : (p.name === "Tulung"
                  ? '<span class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-secondary/20 text-secondary">Pengembangan</span>'
                  : '<span class="text-[9px] font-mono text-on-surface-variant">GADM 4.1</span>');
              btn.innerHTML = `<div><div class="text-[12px] font-semibold text-on-surface">${p.name}</div><div class="text-[10px] text-on-surface-variant font-mono">${fmtID(p.area_ha, 0)} Ha</div></div>${statusTag}`;
              btn.onclick = function () { selectKecamatan(p.name); };
              container.appendChild(btn);
            });
        }

        // -----------------------------------------------------------------------
        // 5. POPULATE SELECTOR, MODEL BENCHMARK, & EVENT BINDINGS
        // -----------------------------------------------------------------------
        const quickBar = document.getElementById("quick-year-bar");
        PAYLOAD.years_list.forEach(function (yr) {
          const qBtn = document.createElement("button");
          qBtn.type = "button";
          qBtn.className = "quick-yr-btn px-3 py-1 rounded-full font-mono text-[12px] tracking-tight transition-all duration-150 cursor-pointer text-on-surface-variant font-medium hover:text-on-surface hover:bg-surface-container-high/70";
          qBtn.dataset.year = String(yr);
          qBtn.textContent = String(yr);
          qBtn.onclick = function () { setActiveYear(yr); };
          quickBar.appendChild(qBtn);
        });

        const benchList = document.getElementById("model-benchmark-list");
        PAYLOAD.model_benchmark.forEach(function (m) {
          const isNovel = m.model.includes("Agro-Phenological");
          const row = document.createElement("div");
          row.className = "p-2 rounded bg-ground border " + (isNovel ? "border-primary/60" : "border-outline");
          row.innerHTML = `
            <div class="flex items-center justify-between gap-2">
              <span class="font-semibold ${isNovel ? "text-primary" : "text-on-surface"}">${m.model}</span>
              <span class="font-mono font-bold ${isNovel ? "text-primary" : "text-on-surface"}">${fmtID(m.acc, 2)}%</span>
            </div>
            <div class="text-[10px] text-on-surface-variant font-mono mt-0.5">F1-W: ${fmtID(m.f1_w, 2)}% • Recall Srinuk: ${fmtID(m.sr_rec, 2)}%</div>`;
          benchList.appendChild(row);
        });

        populateKecDropdown();
        document.getElementById("kec-dropdown-btn").onclick = function (e) {
          e.stopPropagation();
          document.getElementById("kec-dropdown-menu").classList.toggle("hidden");
        };
        document.getElementById("kec-search-input").oninput = function (e) { populateKecDropdown(e.target.value); };
        document.getElementById("btn-back-delanggu").onclick = function () { selectKecamatan("Delanggu"); };

        // Right Panel Tabs
        function switchTab(tabName) {
          document.querySelectorAll(".tab-btn").forEach(function (b) {
            const active = b.dataset.tab === tabName;
            b.className = "tab-btn py-3 border-b-2 font-label font-semibold text-[12px] whitespace-nowrap " +
              (active ? "border-primary text-primary" : "border-transparent text-on-surface-variant hover:text-on-surface");
            b.setAttribute("aria-selected", active ? "true" : "false");
          });
          document.querySelectorAll(".tab-panel").forEach(function (p) {
            const active = p.id === "tab-panel-" + tabName;
            p.classList.toggle("hidden", !active);
            p.classList.toggle("flex", active);
          });
        }
        document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => switchTab(b.dataset.tab));

        // Map Controls & Left Rail
        document.getElementById("map-zoom-in").onclick = () => map.zoomIn();
        document.getElementById("map-zoom-out").onclick = () => map.zoomOut();
        document.getElementById("map-reset-btn").onclick = () => selectKecamatan(activeKec);
        document.getElementById("rail-home").onclick = () => selectKecamatan("Delanggu");
        document.getElementById("rail-years").onclick = () => document.getElementById("quick-year-bar").classList.toggle("hidden");
        document.getElementById("rail-analytics").onclick = () => switchTab("riwayat");
        document.getElementById("btn-toggle-legend").onclick = () => document.getElementById("map-legend-card").classList.toggle("hidden");

        const toggleLayers = (e) => { e.stopPropagation(); document.getElementById("layer-popover").classList.toggle("hidden"); };
        document.getElementById("map-layers-btn").onclick = toggleLayers;
        document.getElementById("rail-layers").onclick = toggleLayers;
        document.getElementById("btn-close-layers").onclick = () => document.getElementById("layer-popover").classList.add("hidden");

        function setLayerVisibility(key, visible) {
          layerVisibility[key] = visible;
          const chk = document.getElementById("chk-" + key);
          if (chk) chk.checked = visible;
          const legBtn = document.querySelector(`.legend-toggle[data-filter-layer="${key}"]`);
          if (legBtn) legBtn.classList.toggle("opacity-40", !visible);
          if (key === "gadm") renderGadmBoundaries();
          else geoLayer.setStyle(f => styleCluster(f.properties.id));
        }

        ["srinuk", "inpari", "nonsawah", "gadm"].forEach(function (key) {
          document.getElementById("chk-" + key).onchange = function (e) {
            setLayerVisibility(key, e.target.checked);
          };
        });
        document.querySelectorAll(".legend-toggle").forEach(function (btn) {
          btn.onclick = function () {
            const key = btn.dataset.filterLayer;
            setLayerVisibility(key, !layerVisibility[key]);
          };
        });
        document.querySelectorAll("input[name='basemap']").forEach(function (radio) {
          radio.onchange = function (e) {
            map.removeLayer(currentBasemap);
            currentBasemap = basemaps[e.target.value].addTo(map);
          };
        });

        document.getElementById("map-fullscreen-btn").onclick = function () {
          if (!document.fullscreenElement) document.getElementById("app-root").requestFullscreen();
          else document.exitFullscreen();
        };

        // Cluster Search
        document.getElementById("cluster-search").addEventListener("keydown", function (e) {
          if (e.key !== "Enter") return;
          const val = e.target.value.replace("#", "").trim();
          const cid = Number(val);
          const layer = layerByCid.get(cid);
          if (layer) {
            map.fitBounds(layer.getBounds(), { maxZoom: 17, padding: [40, 40] });
            selectCluster(cid, true);
          }
        });

        // Sliders
        document.getElementById("sim-prod-slider").oninput = updateSimulatorAndCharts;
        document.getElementById("sim-rendemen-slider").oninput = updateSimulatorAndCharts;
        document.getElementById("sim-unit-select").onchange = updateSimulatorAndCharts;

        // Export Downloads
        document.getElementById("btn-export-menu").onclick = function (e) {
          e.stopPropagation();
          document.getElementById("export-dropdown").classList.toggle("hidden");
        };
        function triggerDownload(filename, content, mime) {
          const blob = new Blob([content], { type: mime });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url; a.download = filename; a.click();
          URL.revokeObjectURL(url);
        }
        document.getElementById("btn-dl-geojson").onclick = function () {
          const yCl = PAYLOAD.years_data[String(activeYear)].clusters;
          const lbl = { 0: "Non-Sawah", 1: "Varietas Lain (Inpari 32)", 2: "Rojolele Srinuk" };
          const fc = {
            type: "FeatureCollection",
            features: PAYLOAD.clusters_geojson.features.map(f => {
              const r = yCl[String(f.properties.id)];
              return {
                type: "Feature",
                geometry: f.geometry,
                properties: { cluster_id: f.properties.id, area_ha: f.properties.ha, tahun: activeYear, prediksi: lbl[r[0]], puncak_evi: r[1], amplitudo_evi: r[2], d_srinuk: r[3], d_inpari: r[4] }
              };
            })
          };
          triggerDownload(`delanggu_srinuk_${activeYear}_mk.geojson`, JSON.stringify(fc), "application/geo+json");
        };
        document.getElementById("btn-dl-csv").onclick = function () {
          const header = "Tahun,Srinuk_Klaster,Srinuk_Ha,Inpari_Klaster,Inpari_Ha,NonSawah_Klaster,NonSawah_Ha,Est_Gabah_Srinuk_Ton,Est_Beras_Srinuk_Ton\n";
          const rows = PAYLOAD.years_list.map(y => {
            const s = PAYLOAD.years_data[String(y)].summary;
            return [y, s.srinuk_n, s.srinuk_ha, s.inpari_n, s.inpari_ha, s.nonsawah_n, s.nonsawah_ha, s.gkg_srinuk, s.beras_srinuk].join(",");
          }).join("\n");
          triggerDownload("delanggu_tren_srinuk_2019_2025.csv", header + rows, "text/csv;charset=utf-8;");
        };

        // Modal & Outside Click Close
        document.getElementById("btn-info-modal").onclick = () => document.getElementById("info-modal").classList.remove("hidden");
        document.getElementById("btn-close-modal").onclick = () => document.getElementById("info-modal").classList.add("hidden");
        document.addEventListener("click", function (e) {
          if (!e.target.closest("#kec-dropdown-menu") && !e.target.closest("#kec-dropdown-btn")) {
            document.getElementById("kec-dropdown-menu").classList.add("hidden");
          }
          if (!e.target.closest("#export-dropdown") && !e.target.closest("#btn-export-menu")) {
            document.getElementById("export-dropdown").classList.add("hidden");
          }
          if (!e.target.closest("#layer-popover") && !e.target.closest("#map-layers-btn") && !e.target.closest("#rail-layers")) {
            document.getElementById("layer-popover").classList.add("hidden");
          }
        });

        // Initial render
        selectKecamatan(activeKec);
        setActiveYear(activeYear);
        selectCluster(activeCid, false);
}

initSrinukGIS();
