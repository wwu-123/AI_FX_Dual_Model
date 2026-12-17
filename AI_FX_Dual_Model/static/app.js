let chart = null;
let toastTimer;
function toast(text, ms=3500){const el=document.getElementById("toast");el.textContent=text;el.classList.add("show");clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove("show"),ms)}
async function api(url, options={}) {
  const response=await fetch(url,{headers:{"Content-Type":"application/json",...(options.headers||{})},...options});
  let data; try{data=await response.json()}catch{throw new Error("伺服器回傳格式錯誤。")}
  if(!response.ok||data.success===false)throw new Error(data.error||"資料處理失敗。");
  return data;
}
function fmt(v,d=7){return v===null||v===undefined||!Number.isFinite(Number(v))?"—":Number(v).toLocaleString("zh-TW",{maximumFractionDigits:d})}
function pct(v){if(v===null||v===undefined||!Number.isFinite(Number(v)))return"—";const n=Number(v);const digits=Math.abs(n)<0.01?6:4;return`${n>=0?"+":""}${n.toFixed(digits)}%`}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function status(s){document.getElementById("statusText").textContent=s}

async function loadDashboard(){
  const data=await api("/api/dashboard");
  const entries=Object.entries(data.currencies);
  const hasData=entries.some(([,v])=>v.latest);
  if(!hasData){document.getElementById("rateCards").innerHTML='<div class="empty">資料庫目前沒有匯率資料，請按右上角「同步歷史匯率」。</div>';status("尚未載入資料，請先同步歷史匯率。");return}
  document.getElementById("rateCards").innerHTML=entries.map(([c,item])=>{
    const x=item.latest;if(!x)return`<div class="rate-card">${c} 尚無資料</div>`;
    const cls=x.change_pct===null?"":x.change_pct>=0?"positive":"negative";
    return`<div class="rate-card"><div class="rate-top"><div><span class="code">${c}</span><span class="name">${item.name}</span></div><span class="currency-icon">${c.slice(0,2)}</span></div><div class="rate-value">${fmt(x.rate,8)}</div><div class="meta"><span>1 TWD = ${fmt(x.rate,8)} ${c}</span><b class="${cls}">${pct(x.change_pct)}</b></div><div class="meta"><span>資料日期 ${esc(x.rate_date)}</span><span>${item.observations} 筆</span></div></div>`;
  }).join("");
  status(`已載入 ${data.total_observations.toLocaleString("zh-TW")} 筆匯率觀測資料。`);
}
async function loadHistory(){
  const c=document.getElementById("chartCurrency").value,days=document.getElementById("chartDays").value;
  document.getElementById("csvLink").href=`/api/export?currency=${c}`;
  const data=await api(`/api/history?currency=${c}&days=${days}`);
  if(chart)chart.destroy();
  const ctx=document.getElementById("historyChart").getContext("2d");
  chart=new Chart(ctx,{type:"line",data:{labels:data.data.map(x=>x.date),datasets:[{label:`1 TWD = x ${c}`,data:data.data.map(x=>x.rate),borderColor:"#177e78",backgroundColor:"rgba(23,126,120,.10)",fill:true,tension:.23,pointRadius:0,pointHoverRadius:4,borderWidth:2}]},options:{responsive:true,maintainAspectRatio:false,interaction:{intersect:false,mode:"index"},plugins:{legend:{display:false},tooltip:{callbacks:{label:x=>` ${fmt(x.parsed.y,8)} ${c}`}}},scales:{x:{grid:{display:false},ticks:{maxTicksLimit:7,color:"#84939b",font:{size:10}}},y:{grid:{color:"#edf1f2"},ticks:{color:"#84939b",font:{size:10}}}}}});
  document.getElementById("chartFoot").textContent=data.count?`共 ${data.count} 筆｜${data.data[0].date} 至 ${data.data[data.data.length-1].date}｜${data.quote_convention}`:(data.message||"尚無資料。");
}
async function syncRates(){
  const btn=document.getElementById("syncBtn");btn.disabled=true;btn.textContent="同步中…";status("正在取得歷史匯率資料，請稍候。");
  try{const d=await api("/api/sync",{method:"POST",body:JSON.stringify({years:Number(document.getElementById("syncYears").value)})});toast(`同步完成：取得 ${d.received_rows.toLocaleString("zh-TW")} 筆資料。`);await loadDashboard();await loadHistory();}
  catch(e){toast(e.message,6000);status(`同步失敗：${e.message}`)}
  finally{btn.disabled=false;btn.textContent="同步歷史匯率"}
}


function renderModel(d){
  const regRows=Object.entries(d.regression_scores||d.scores||{}).map(([name,x])=>
    `<tr><td>${esc(name)}</td><td>${fmt(x.holdout_mae,9)}</td><td>${fmt(x.holdout_rmse,9)}</td><td>${fmt(x.cv_mae,9)}</td></tr>`
  ).join("");

  const cls=d.classification||{};
  const clsRows=Object.entries(cls.holdout||{}).map(([name,x])=>
    `<tr><td>${esc(name)}</td><td>${x.accuracy==null?"—":fmt(x.accuracy*100,1)+"%"}</td><td>${x.balanced_accuracy==null?"—":fmt(x.balanced_accuracy*100,1)+"%"}</td><td>${x.macro_f1==null?"—":fmt(x.macro_f1,3)}</td></tr>`
  ).join("");

  const probs=cls.probabilities||{"下降":0,"持平":1,"上升":0};
  const clsPrediction=cls.prediction||"持平";
  const regStatus=d.model_status==="優於基準"?"positive":"negative";
  const clsStatus=cls.model_status==="優於方向基準"?"positive":"negative";
  const rateChangeClass=d.predicted_change_pct>=0?"positive":"negative";

  document.getElementById("modelResult").className="model-result";
  document.getElementById("modelResult").innerHTML=`
    <div class="muted">最新資料日：${esc(d.latest_date)}｜預測期間：${d.horizon_trading_days} 個交易日</div>
    <div class="dual-model-grid">
      <div class="dual-model-card">
        <div class="dual-label">模型 A｜匯率數值預測（回歸）</div>
        <div class="forecast">${fmt(d.predicted_rate,9)} <small>${d.currency}</small></div>
        <div class="muted">目前 ${fmt(d.current_rate,9)} → 預測 ${fmt(d.predicted_rate,9)}</div>
        <div class="model-kpis">
          <div><span>預測變化</span><b class="${rateChangeClass}">${pct(d.predicted_change_pct)}</b></div>
          <div><span>最佳模型</span><b>${esc(d.best_model)}</b></div>
          <div><span>CV MAE</span><b>${fmt(d.best_cv_mae,9)}</b></div>
          <div><span>是否優於 Naive</span><b class="${regStatus}">${esc(d.model_status)}</b></div>
        </div>
      </div>
      <div class="dual-model-card">
        <div class="dual-label">模型 B｜漲跌方向分類</div>
        <div class="forecast direction-forecast">${esc(clsPrediction)}</div>
        <div class="muted">分類模型：${esc(cls.best_model||"無模型")}</div>
        <div class="probability-bars">
          ${["上升","持平","下降"].map(label=>`<div class="prob-row"><span>${label}</span><div class="prob-track"><i style="width:${Math.max(0,Math.min(100,(probs[label]||0)*100))}%"></i></div><b>${fmt((probs[label]||0)*100,1)}%</b></div>`).join("")}
        </div>
        <div class="model-kpis">
          <div><span>最高方向機率</span><b>${fmt((cls.confidence||0)*100,1)}%</b></div>
          <div><span>CV Balanced Accuracy</span><b>${cls.cv_balanced_accuracy==null?"—":fmt(cls.cv_balanced_accuracy*100,1)+"%"}</b></div>
          <div><span>優於多數類別基準</span><b class="${clsStatus}">${esc(cls.model_status||"無結果")}</b></div>
          <div><span>相較基準改善</span><b>${fmt(cls.cv_improvement_pp||0,2)} pp</b></div>
        </div>
      </div>
    </div>
    <div class="subheading">回歸模型評估</div>
    <table class="table"><thead><tr><th>模型</th><th>測試 MAE</th><th>測試 RMSE</th><th>CV MAE</th></tr></thead><tbody>${regRows}</tbody></table>
    <div class="subheading">方向分類模型評估（測試集）</div>
    <table class="table"><thead><tr><th>模型</th><th>Accuracy</th><th>Balanced Accuracy</th><th>Macro F1</th></tr></thead><tbody>${clsRows}</tbody></table>
    <div class="note">特徵數：${d.feature_count}｜訓練樣本：${d.training_observations}｜測試樣本：${d.test_observations}。${esc(d.prediction_meaning)}</div>
    <div class="note">方向分類將未來相對變化高於 +${fmt(cls.direction_deadband_pct||0.05,2)}% 標記為上升，低於 -${fmt(cls.direction_deadband_pct||0.05,2)}% 標記為下降，其餘為持平。此門檻為專題設定，尚非經實證最佳化。類別分布：${Object.entries(cls.class_distribution_pct||{}).map(([k,v])=>`${k} ${fmt(v,1)}%`).join("｜")}。</div>
    <div class="note">${esc(cls.probability_note||"分類模型機率為模型估計值，未經機率校準。")}</div>
    <div class="note">回歸模型誤差參考區間：${fmt(d.prediction_lower,9)} ～ ${fmt(d.prediction_upper,9)} ${d.currency}；以測試集 MAE 作簡化尺度，並非統計保證區間。</div>
    <div class="note"><b>解讀：</b>回歸模型估計匯率數值；分類模型估計方向機率。策略推薦還會檢查分類模型是否優於多數類別基準、最高機率及回歸訊號是否矛盾。</div>`;
}
async function trainModel(){
  const btn=document.getElementById("trainBtn");btn.disabled=true;btn.textContent="模型訓練中…";document.getElementById("modelResult").textContent="正在建立特徵並訓練模型。";
  try{const d=await api("/api/train",{method:"POST",body:JSON.stringify({currency:document.getElementById("modelCurrency").value,horizon_days:Number(document.getElementById("modelHorizon").value)})});renderModel(d);toast("模型分析完成。")}
  catch(e){document.getElementById("modelResult").textContent=e.message;toast(e.message,6000)}
  finally{btn.disabled=false;btn.textContent="執行模型分析"}
}


function renderStrategy(d){
  const r=d.recommendation;
  const f=d.forecast;
  const rows=Object.entries(d.backtest.strategies).map(([name,x])=>
    `<tr>
      <td>${esc(name)}</td>
      <td>${fmt(x.average_received,4)}</td>
      <td class="${x.avg_difference_pct_vs_immediate>=0?"positive":"negative"}">${pct(x.avg_difference_pct_vs_immediate)}</td>
      <td>${fmt(x.beat_immediate_windows_pct,1)}%</td>
    </tr>`
  ).join("");

  const probs=r.direction_probabilities||{"下降":0,"持平":1,"上升":0};
  const signalBadge=r.signal_accepted
    ? '<span class="signal-good">方向訊號通過</span>'
    : '<span class="signal-caution">方向訊號未通過可靠度門檻</span>';

  const forecastBlock=f
    ? `<div class="forecast-metrics">
        <div><span>分類模型</span><b>${esc(r.classifier_name||"—")}</b></div>
        <div><span>方向預測</span><b>${esc(r.signal_direction||"—")}</b></div>
        <div><span>最高方向機率</span><b>${fmt((r.signal_confidence||0)*100,1)}%</b></div>
        <div><span>預測上升機率</span><b>${fmt((probs["上升"]||0)*100,1)}%</b></div>
        <div><span>預測持平機率</span><b>${fmt((probs["持平"]||0)*100,1)}%</b></div>
        <div><span>預測下降機率</span><b>${fmt((probs["下降"]||0)*100,1)}%</b></div>
        <div><span>回歸模型預測變化</span><b class="${f.predicted_change_pct>=0?"positive":"negative"}">${pct(f.predicted_change_pct)}</b></div>
        <div><span>回歸模型方向</span><b>${esc(f.regression_direction||"不明確")}</b></div>
        <div><span>分類 CV Balanced Accuracy</span><b>${r.cv_balanced_accuracy==null?"—":fmt(r.cv_balanced_accuracy*100,1)+"%"}</b></div>
      </div>`
    : `<div class="note">模型預測無法產生：${esc(d.forecast_error||"資料不足或模型執行失敗。")}；本次採分批換匯作為中性方案。</div>`;

  const planRows=r.execution_plan.map(item=>
    `<tr><td>${esc(item.when)}</td><td>${fmt(item.allocation_pct,1)}%</td><td>NT$ ${fmt(item.amount_twd,0)}</td></tr>`
  ).join("");

  const targetInfo=r.target_rate!==null && r.target_rate!==undefined
    ? `<div class="target-line">建議目標參考匯率：<b>1 TWD = ${fmt(r.target_rate,9)} ${d.currency}</b>；若期限內未達目標，第 ${d.horizon_days} 個交易日仍須執行換匯。</div>`
    : "";

  const thresholdText=r.thresholds
    ? `方向訊號門檻：最高機率至少 ${fmt(r.thresholds.min_probability*100,0)}%；CV Balanced Accuracy 至少 ${fmt(r.thresholds.min_balanced_accuracy*100,0)}%；相較多數類別基準改善至少 ${fmt(r.thresholds.min_improvement_pp,1)} 個百分點。`
    : "";

  document.getElementById("strategyResult").innerHTML=`
    <div class="recommend">
      <div class="recommend-top">
        <div class="recommend-tag">AI STRATEGY DECISION</div>
        ${signalBadge}
      </div>
      <h3>${esc(r.strategy_label)}</h3>
      <p>${esc(r.strategy_description)}</p>
      <div class="strategy-direction">分類模型方向：${esc(r.signal_direction||"不明確")}</div>
      ${targetInfo}
      ${r.target_rate_note?`<div class="target-line">${esc(r.target_rate_note)}</div>`:""}
    </div>
    ${forecastBlock}
    <div class="decision-reason"><b>為什麼推薦這個策略？</b><p>${esc(r.reason)}</p></div>
    <div class="subheading">建議執行安排</div>
    <table class="table"><thead><tr><th>執行時間</th><th>配置比例</th><th>換匯金額</th></tr></thead><tbody>${planRows}</tbody></table>
    <div class="note">${thresholdText}</div>
    <div class="subheading">三種策略歷史回測比較</div>
    <div class="muted">回測期間：${d.horizon_days} 個匯率觀測日｜不重疊區間數：${d.backtest.backtest_windows}｜風險偏好：${riskLabel(d.risk_profile)}</div>
    <table class="table"><thead><tr><th>策略</th><th>平均取得 ${d.currency}</th><th>相較立即換匯</th><th>勝過立即換匯區間</th></tr></thead><tbody>${rows}</tbody></table>
    <div class="note"><b>歷史回測解讀：</b>${esc(d.backtest.interpretation)}</div>
    <div class="note"><b>風險提醒：</b>${esc(r.risk_warning)}</div>
    <div class="note">${esc(d.disclaimer)}</div>`;
}

function riskLabel(value){
  return ({
    conservative:"保守型",
    balanced:"中性型",
    aggressive:"積極型"
  })[value]||value;
}
async function runStrategy(){
  const btn=document.getElementById("strategyBtn");btn.disabled=true;btn.textContent="計算回測中…";
  const body={amount_twd:Number(document.getElementById("amountTwd").value),currency:document.getElementById("strategyCurrency").value,horizon_days:Number(document.getElementById("horizonDays").value),risk_profile:document.getElementById("riskProfile").value,fee_twd:Number(document.getElementById("feeTwd").value),target_pct:Number(document.getElementById("targetPct").value)};
  try{const d=await api("/api/strategy",{method:"POST",body:JSON.stringify(body)});renderStrategy(d);toast("策略回測完成。")}
  catch(e){document.getElementById("strategyResult").innerHTML=`<div class="placeholder">${esc(e.message)}</div>`;toast(e.message,6000)}
  finally{btn.disabled=false;btn.textContent="AI 判斷並比較策略"}
}
document.getElementById("syncBtn").addEventListener("click",syncRates);
document.getElementById("chartCurrency").addEventListener("change",loadHistory);
document.getElementById("chartDays").addEventListener("change",loadHistory);
document.getElementById("trainBtn").addEventListener("click",trainModel);
document.getElementById("strategyBtn").addEventListener("click",runStrategy);
(async()=>{try{await loadDashboard();await loadHistory()}catch(e){status(`載入錯誤：${e.message}`)}})();
