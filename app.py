"""Веб-интерфейс расчетной работы для варианта 20.

Запуск:
    python3 app.py

Затем открыть в браузере: http://127.0.0.1:8000

Сервер использует только стандартную библиотеку Python. Расчеты выполняются
набором функций из variant20.py, а графики представлены интерактивными SVG.
"""

from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import variant20


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Расчетная работа: вариант 20</title>
  <style>
    :root { color-scheme: dark; --bg:#09111f; --card:#111d30; --line:#263753; --text:#edf4ff; --muted:#a8b8cf; --cyan:#59d4ff; --orange:#ffbd59; --green:#74df9a; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font-family:Inter,Segoe UI,Arial,sans-serif; }
    header { padding:24px clamp(16px,4vw,48px); border-bottom:1px solid var(--line); background:#0d1828; }
    h1,h2,h3,p { margin-top:0; }
    h1 { margin-bottom:8px; }
    main { max-width:1400px; margin:auto; padding:24px clamp(16px,4vw,48px) 48px; }
    .subtle { color:var(--muted); }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:16px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; box-shadow:0 8px 24px #0003; }
    .wide { grid-column:1/-1; }
    .tabs { display:flex; gap:8px; margin:18px 0; }
    .tab { border:1px solid var(--line); border-radius:999px; background:#15243a; color:var(--text); padding:9px 16px; cursor:pointer; }
    .tab.active { background:#1d4b70; border-color:#4fa3d1; }
    .panel { display:none; }
    .panel.active { display:block; }
    .plot { position:relative; width:100%; min-height:360px; }
    svg { width:100%; height:auto; display:block; background:#0b1524; border-radius:10px; }
    .tooltip { position:absolute; z-index:5; pointer-events:none; display:none; background:#06101c; border:1px solid #79c5ef; border-radius:8px; padding:8px 10px; font-size:13px; white-space:pre-line; box-shadow:0 6px 18px #0008; }
    table { border-collapse:collapse; width:100%; }
    th,td { border-bottom:1px solid var(--line); padding:8px; text-align:right; }
    th:first-child,td:first-child { text-align:left; }
    code { color:#d3eaff; }
    .status { display:inline-block; padding:4px 8px; border-radius:999px; background:#123526; color:var(--green); }
  </style>
</head>
<body>
<header>
  <h1>Численное решение расчетной работы</h1>
  <p class="subtle">Вариант 20 · ОДУ и начально-краевая задача ПДУ</p>
</header>
<main>
  <div class="tabs">
    <button class="tab active" data-target="task1">Задание 1</button>
    <button class="tab" data-target="task2">Задание 2</button>
    <button class="tab" data-target="conditions">Условия и проверки</button>
  </div>

  <section id="task1" class="panel active">
    <div class="grid">
      <article class="card wide">
        <h2>Сравнение численных методов и точного решения</h2>
        <div id="odePlot" class="plot"></div>
      </article>
      <article class="card wide">
        <h2>Сходимость при измельчении сетки</h2>
        <div id="convergencePlot" class="plot"></div>
      </article>
      <article class="card wide">
        <h2>Контрольные значения</h2>
        <div id="odeTable"></div>
      </article>
    </div>
  </section>

  <section id="task2" class="panel">
    <div class="grid">
      <article class="card wide">
        <h2>Профиль решения при t = 10 с</h2>
        <div id="profilePlot" class="plot"></div>
      </article>
      <article class="card">
        <h2>Тепловая карта u(x,t)</h2>
        <div id="heatmapPlot" class="plot"></div>
      </article>
      <article class="card">
        <h2>Временные срезы</h2>
        <div id="slicesPlot" class="plot"></div>
      </article>
    </div>
  </section>

  <section id="conditions" class="panel">
    <div class="grid">
      <article class="card">
        <h2>Исходные условия задания 1</h2>
        <p><code>y'' + y'/x - 2y/x² = x</code></p>
        <p><code>y(0.7) = 0</code></p>
        <p><code>-y'(1) + 0.5y(1) = 1</code></p>
      </article>
      <article class="card">
        <h2>Исходные условия задания 2</h2>
        <p><code>u_t = 0.5u_xx + 0.1u_x + 0.2u + 2exp(-x/L-t/tкон)</code></p>
        <p><code>-0.1u_x(0,t) + u(0,t) = cos(t/tкон)</code></p>
        <p><code>u(L,t) = exp(-t/tкон)</code></p>
        <p><code>u(x,0) = 1-x/L, L=0.5, tкон=10</code></p>
      </article>
      <article class="card wide">
        <h2>Проверка невязок и сходимости</h2>
        <div id="checks"></div>
      </article>
      <article class="card wide">
        <h2>Пошаговое объяснение МКР</h2>
        <ol>
          <li>На отрезке [0.7,1] строится сетка с шагом h.</li>
          <li>Внутренние производные заменяются центральными разностями.</li>
          <li>Условие на левом конце задает первую строку матрицы.</li>
          <li>Правое смешанное условие аппроксимируется разностью назад второго порядка.</li>
          <li>Полученная система решается методом Гаусса.</li>
          <li>Для ПДУ на каждом временном слое строится трехдиагональная система и решается методом прогонки.</li>
        </ol>
      </article>
    </div>
  </section>
</main>
<script>
const NS = "http://www.w3.org/2000/svg";

function svgElement(name, attrs={}) {
  const node = document.createElementNS(NS, name);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function showTooltip(target, text, event) {
  const tip = target.querySelector(".tooltip");
  if (!tip) return;
  tip.textContent = text;
  tip.style.display = "block";
  const rect = target.getBoundingClientRect();
  const maxLeft = Math.max(8, rect.width - tip.offsetWidth - 8);
  const maxTop = Math.max(8, rect.height - tip.offsetHeight - 8);
  tip.style.left = Math.max(8, Math.min(maxLeft, event.clientX - rect.left + 12)) + "px";
  tip.style.top = Math.max(8, Math.min(maxTop, event.clientY - rect.top - 12)) + "px";
}

function hideTooltip(target) {
  const tip = target.querySelector(".tooltip");
  if (tip) tip.style.display = "none";
}

function linePlot(containerId, series, options={}) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  container.appendChild(tooltip);

  const w=900,h=360,m={l:70,r:25,t:25,b:55};
  const svg=svgElement("svg",{viewBox:`0 0 ${w} ${h}`});
  container.appendChild(svg);
  const allX=series.flatMap(s=>s.data.map(p=>p.x));
  const allY=series.flatMap(s=>s.data.map(p=>p.y));
  const xmin=options.xmin ?? Math.min(...allX), xmax=options.xmax ?? Math.max(...allX);
  let ymin=options.ymin ?? Math.min(...allY), ymax=options.ymax ?? Math.max(...allY);
  if (ymin===ymax) { ymin-=1; ymax+=1; }
  const X=x=>m.l+(x-xmin)/(xmax-xmin)*(w-m.l-m.r);
  const Y=y=>h-m.b-(y-ymin)/(ymax-ymin)*(h-m.t-m.b);
  const plotWidth=w-m.l-m.r, plotHeight=h-m.t-m.b;

  for(let i=0;i<=5;i++) {
    const x=m.l+i*(w-m.l-m.r)/5;
    const xv=xmin+i*(xmax-xmin)/5;
    svg.appendChild(svgElement("line",{x1:x,y1:m.t,x2:x,y2:h-m.b,stroke:"#263753","stroke-width":"1"}));
    const tx=svgElement("text",{x,y:h-m.b+25,"text-anchor":"middle",fill:"#a8b8cf","font-size":"12"});
    tx.textContent=xv.toFixed(options.xDigits??2); svg.appendChild(tx);
  }
  for(let i=0;i<=5;i++) {
    const y=m.t+i*(h-m.t-m.b)/5;
    const yv=ymax-i*(ymax-ymin)/5;
    svg.appendChild(svgElement("line",{x1:m.l,y1:y,x2:w-m.r,y2:y,stroke:"#263753","stroke-width":"1"}));
    const ty=svgElement("text",{x:m.l-10,y:y+4,"text-anchor":"end",fill:"#a8b8cf","font-size":"12"});
    ty.textContent=yv.toFixed(options.yDigits??4); svg.appendChild(ty);
  }

  series.forEach((s)=>{
    const points=s.data.map(p=>`${X(p.x)},${Y(p.y)}`).join(" ");
    svg.appendChild(svgElement("polyline",{points,fill:"none",stroke:s.color,"stroke-width":"2.5"}));
    s.data.forEach((p,index)=>{
      if(index%options.pointStep!==0 && index!==s.data.length-1) return;
      const c=svgElement("circle",{cx:X(p.x),cy:Y(p.y),r:4,fill:s.color,stroke:"#09111f","stroke-width":"1"});
      svg.appendChild(c);
    });
  });

  const hoverX=svgElement("line",{y1:m.t,y2:h-m.b,stroke:"#edf4ff","stroke-width":"1","stroke-dasharray":"4 4",display:"none","pointer-events":"none"});
  const hoverY=svgElement("line",{x1:m.l,x2:w-m.r,stroke:"#edf4ff","stroke-width":"1","stroke-dasharray":"4 4",display:"none","pointer-events":"none"});
  svg.appendChild(hoverX);
  svg.appendChild(hoverY);
  const hoverPoints=series.map(s=>{
    const marker=svgElement("circle",{r:5,fill:s.color,stroke:"#fff","stroke-width":"1.5",display:"none","pointer-events":"none"});
    svg.appendChild(marker);
    return marker;
  });
  function valueAtX(data,x) {
    if (!data.length || x<data[0].x || x>data[data.length-1].x) return null;
    for(let i=1;i<data.length;i++) {
      if(x<=data[i].x) {
        const left=data[i-1], right=data[i];
        const fraction=(x-left.x)/(right.x-left.x);
        return left.y+fraction*(right.y-left.y);
      }
    }
    return data[data.length-1].y;
  }
  svg.addEventListener("mousemove",event=>{
    const point=svg.createSVGPoint();
    point.x=event.clientX;
    point.y=event.clientY;
    const svgPoint=point.matrixTransform(svg.getScreenCTM().inverse());
    if(svgPoint.x<m.l || svgPoint.x>w-m.r || svgPoint.y<m.t || svgPoint.y>h-m.b) {
      hideTooltip(container);
      hoverX.setAttribute("display","none");
      hoverY.setAttribute("display","none");
      hoverPoints.forEach(marker=>marker.setAttribute("display","none"));
      return;
    }
    const x=xmin+(svgPoint.x-m.l)/plotWidth*(xmax-xmin);
    const y=ymax-(svgPoint.y-m.t)/plotHeight*(ymax-ymin);
    hoverX.setAttribute("x1",svgPoint.x);
    hoverX.setAttribute("x2",svgPoint.x);
    hoverX.setAttribute("display","block");
    hoverY.setAttribute("y1",svgPoint.y);
    hoverY.setAttribute("y2",svgPoint.y);
    hoverY.setAttribute("display","block");
    const lines=[`x=${x.toFixed(6)}`,`y=${y.toFixed(6)}`];
    series.forEach((s,index)=>{
      const value=valueAtX(s.data,x);
      if(value===null) {
        hoverPoints[index].setAttribute("display","none");
        return;
      }
      hoverPoints[index].setAttribute("cx",X(x));
      hoverPoints[index].setAttribute("cy",Y(value));
      hoverPoints[index].setAttribute("display","block");
      lines.push(`${s.name}: ${value.toFixed(6)}`);
    });
    showTooltip(container,lines.join("\n"),event);
  });
  svg.addEventListener("mouseleave",()=>hideTooltip(container));

  const lx=options.legendX??m.l;
  series.forEach((s,i)=>{
    svg.appendChild(svgElement("line",{x1:lx+i*180,y1:18,x2:lx+28+i*180,y2:18,stroke:s.color,"stroke-width":"3"}));
    const text=svgElement("text",{x:lx+34+i*180,y:22,fill:"#edf4ff","font-size":"12"});
    text.textContent=s.name; svg.appendChild(text);
  });
  if(options.xlabel) {
    const tx=svgElement("text",{x:w/2,y:h-8,"text-anchor":"middle",fill:"#a8b8cf","font-size":"13"});
    tx.textContent=options.xlabel; svg.appendChild(tx);
  }
  if(options.ylabel) {
    const ty=svgElement("text",{x:16,y:h/2,"text-anchor":"middle",fill:"#a8b8cf","font-size":"13",transform:`rotate(-90 16 ${h/2})`});
    ty.textContent=options.ylabel; svg.appendChild(ty);
  }
}

function heatmap(containerId, xValues, timeValues, matrix) {
  const container=document.getElementById(containerId);
  container.innerHTML="";
  const tooltip=document.createElement("div"); tooltip.className="tooltip"; container.appendChild(tooltip);
  const w=900,h=360,m={l:65,r:25,t:25,b:55};
  const svg=svgElement("svg",{viewBox:`0 0 ${w} ${h}`}); container.appendChild(svg);
  const flat=matrix.flat(); const min=Math.min(...flat),max=Math.max(...flat);
  const cw=(w-m.l-m.r)/xValues.length, ch=(h-m.t-m.b)/timeValues.length;
  const plotWidth=w-m.l-m.r, plotHeight=h-m.t-m.b;
  function color(v) {
    const t=(v-min)/(max-min||1);
    const r=Math.round(68+187*t), g=Math.round(1+153*(1-t)), b=Math.round(84+171*(1-t));
    return `rgb(${r},${g},${b})`;
  }
  timeValues.forEach((time,j)=>{
    xValues.forEach((x,i)=>{
      const rect=svgElement("rect",{x:m.l+i*cw,y:h-m.b-(j+1)*ch,width:cw+0.5,height:ch+0.5,fill:color(matrix[j][i])});
      svg.appendChild(rect);
    });
  });
  const hoverX=svgElement("line",{y1:m.t,y2:h-m.b,stroke:"#edf4ff","stroke-width":"1","stroke-dasharray":"4 4",display:"none","pointer-events":"none"});
  const hoverY=svgElement("line",{x1:m.l,x2:w-m.r,stroke:"#edf4ff","stroke-width":"1","stroke-dasharray":"4 4",display:"none","pointer-events":"none"});
  svg.appendChild(hoverX);
  svg.appendChild(hoverY);
  function valueAtIndex(values,index) {
    const left=Math.floor(index), right=Math.min(left+1,values.length-1);
    const fraction=index-left;
    return values[left]+fraction*(values[right]-values[left]);
  }
  svg.addEventListener("mousemove",event=>{
    const point=svg.createSVGPoint();
    point.x=event.clientX;
    point.y=event.clientY;
    const svgPoint=point.matrixTransform(svg.getScreenCTM().inverse());
    if(svgPoint.x<m.l || svgPoint.x>w-m.r || svgPoint.y<m.t || svgPoint.y>h-m.b) {
      hideTooltip(container);
      hoverX.setAttribute("display","none");
      hoverY.setAttribute("display","none");
      return;
    }
    const xIndex=(svgPoint.x-m.l)/plotWidth*(xValues.length-1);
    const timeIndex=(h-m.b-svgPoint.y)/plotHeight*(timeValues.length-1);
    const lowerTime=Math.floor(timeIndex), upperTime=Math.min(lowerTime+1,timeValues.length-1);
    const rowFraction=timeIndex-lowerTime;
    const lowerValue=valueAtIndex(matrix[lowerTime],xIndex);
    const upperValue=valueAtIndex(matrix[upperTime],xIndex);
    const value=lowerValue+rowFraction*(upperValue-lowerValue);
    const x=valueAtIndex(xValues,xIndex), time=valueAtIndex(timeValues,timeIndex);
    hoverX.setAttribute("x1",svgPoint.x);
    hoverX.setAttribute("x2",svgPoint.x);
    hoverX.setAttribute("display","block");
    hoverY.setAttribute("y1",svgPoint.y);
    hoverY.setAttribute("y2",svgPoint.y);
    hoverY.setAttribute("display","block");
    showTooltip(container,`x=${x.toFixed(6)} м\nt=${time.toFixed(4)} с\nu=${value.toFixed(6)}`,event);
  });
  svg.addEventListener("mouseleave",()=>hideTooltip(container));
  [0,timeValues.length-1].forEach((j)=>{
    const ty=svgElement("text",{x:m.l-10,y:h-m.b-j*(h-m.t-m.b)/(timeValues.length-1)+4,"text-anchor":"end",fill:"#a8b8cf","font-size":"11"});
    ty.textContent=timeValues[j].toFixed(1); svg.appendChild(ty);
  });
  [0,xValues.length-1].forEach((i)=>{
    const tx=svgElement("text",{x:m.l+i*(w-m.l-m.r)/(xValues.length-1),y:h-m.b+22,"text-anchor":"middle",fill:"#a8b8cf","font-size":"11"});
    tx.textContent=xValues[i].toFixed(2); svg.appendChild(tx);
  });
}

async function loadData() {
  const response=await fetch("/api/results");
  if(!response.ok) throw new Error(await response.text());
  return response.json();
}

document.querySelectorAll(".tab").forEach(button=>{
  button.addEventListener("click",()=>{
    document.querySelectorAll(".tab").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p=>p.classList.remove("active"));
    button.classList.add("active");
    document.getElementById(button.dataset.target).classList.add("active");
  });
});

loadData().then(data=>{
  linePlot("odePlot",[
    {name:"МКР",color:"#59d4ff",data:data.ode.x.map((x,i)=>({x,y:data.ode.fd[i]}))},
    {name:"МКЭ",color:"#ffbd59",data:data.ode.x.map((x,i)=>({x,y:data.ode.fem[i]}))},
    {name:"Точное решение",color:"#74df9a",data:data.ode.x.map((x,i)=>({x,y:data.ode.exact[i]}))}
  ],{pointStep:3,xDigits:3,yDigits:6,xlabel:"x",ylabel:"y(x)"});

  linePlot("convergencePlot",[
    {name:"МКР",color:"#59d4ff",data:data.convergence.sizes.map((n,i)=>({x:n,y:data.convergence.fd[i]}))},
    {name:"МКЭ",color:"#ffbd59",data:data.convergence.sizes.map((n,i)=>({x:n,y:data.convergence.fem[i]}))}
  ],{pointStep:1,xDigits:0,yDigits:7,xmin:8,xmax:100,xlabel:"Число разбиений",ylabel:"RMS-погрешность"});

  const rows=data.ode.control.map(r=>`<tr><td>${r.x.toFixed(2)}</td><td>${r.fd.toFixed(8)}</td><td>${r.fem.toFixed(8)}</td><td>${r.exact.toFixed(8)}</td></tr>`).join("");
  document.getElementById("odeTable").innerHTML=`<table><tr><th>x</th><th>МКР</th><th>МКЭ</th><th>Точное</th></tr>${rows}</table>`;

  linePlot("profilePlot",[{
    name:"u(x,10)",
    color:"#59d4ff",
    data:data.pde.x.map((x,i)=>({x,y:data.pde.final[i]}))
  }],{pointStep:2,xDigits:3,yDigits:6,xmin:0,xmax:0.5,xlabel:"x, м",ylabel:"u(x,10)"});

  linePlot("slicesPlot",data.pde.slices.map((s,i)=>({
    name:`t=${s.t.toFixed(1)} с`,
    color:["#59d4ff","#74df9a","#ffbd59","#ec77b9"][i%4],
    data:data.pde.x.map((x,j)=>({x,y:s.values[j]}))
  })),{pointStep:2,xDigits:3,yDigits:6,xmin:0,xmax:0.5,xlabel:"x, м",ylabel:"u(x,t)"});

  heatmap("heatmapPlot",data.pde.heat.x,data.pde.heat.t,data.pde.heat.values);

  document.getElementById("checks").innerHTML=`
    <p><span class="status">Проверка выполнена</span></p>
    <table>
      <tr><td>RMS МКР — точное решение</td><td>${data.checks.odeFd.toExponential(3)}</td></tr>
      <tr><td>RMS МКЭ — точное решение</td><td>${data.checks.odeFem.toExponential(3)}</td></tr>
      <tr><td>Расхождение МКР и МКЭ</td><td>${data.checks.methodDifference.toExponential(3)}</td></tr>
      <tr><td>Невязка y(0.7)=0</td><td>${data.checks.leftOde.toExponential(3)}</td></tr>
      <tr><td>Невязка правого условия ОДУ</td><td>${data.checks.rightOde.toExponential(3)}</td></tr>
      <tr><td>Невязка левого условия ПДУ</td><td>${data.checks.leftPde.toExponential(3)}</td></tr>
      <tr><td>Невязка правого условия ПДУ</td><td>${data.checks.rightPde.toExponential(3)}</td></tr>
    </table>`;
}).catch(error=>{
  document.getElementById("task1").insertAdjacentHTML("beforeend",`<p>${error.message}</p>`);
});
</script>
</body>
</html>
"""


def calculate_results() -> dict:
    """Выполнить все численные расчеты один раз для JSON-интерфейса."""
    # Решение ОДУ с сеткой из 60 интервалов.
    x_fd, y_fd = variant20.solve_ode_finite_differences(60)
    x_fem, y_fem = variant20.solve_ode_finite_elements(60)
    y_exact = variant20.solve_ode_analytical(x_fd)

    # Решение ПДУ с сохранением временной истории для тепловой карты.
    x_pde, times, final_values, history = variant20.solve_heat_equation(
        spatial_steps=50,
        time_steps=1000,
        save_history=True,
    )

    # Невязки начально-краевой задачи на последнем временном слое.
    h = x_pde[1] - x_pde[0]
    left_residual = -0.1 * (final_values[1] - final_values[0]) / h + final_values[0] - math.cos(1.0)
    right_residual = final_values[-1] - math.exp(-1.0)

    fd_error = math.sqrt(sum((a-b)**2 for a,b in zip(y_fd,y_exact)) / len(y_exact))
    fem_error = math.sqrt(sum((a-b)**2 for a,b in zip(y_fem,y_exact)) / len(y_exact))
    difference = max(abs(a-b) for a,b in zip(y_fd,y_fem))
    h_fd = x_fd[-1] - x_fd[-2]
    y_prime = (3*y_fd[-1]-4*y_fd[-2]+y_fd[-3])/(2*h_fd)
    right_ode_residual = -y_prime + 0.5*y_fd[-1] - 1.0

    sizes, fd_errors, fem_errors = variant20.get_grid_convergence()

    controls = []
    for target in (0.7, 0.8, 0.9, 1.0):
        i = min(range(len(x_fd)), key=lambda j: abs(x_fd[j]-target))
        controls.append({"x": x_fd[i], "fd": y_fd[i], "fem": y_fem[i], "exact": y_exact[i]})

    heat_indices = [round(i*len(times)/(100-1)) for i in range(100)]
    heat_indices[-1] = len(times)-1
    heat_matrix = [history[i] for i in heat_indices]

    slice_indices = [0, len(times)//10, len(times)//2, len(times)-1]
    slices = [
        {"t": times[i], "values": history[i]}
        for i in slice_indices
    ]

    return {
        "ode": {"x": x_fd, "fd": y_fd, "fem": y_fem, "exact": y_exact, "control": controls},
        "pde": {
            "x": x_pde,
            "times": times,
            "final": final_values,
            "slices": slices,
            "heat": {
                "x": x_pde,
                "t": [times[i] for i in heat_indices],
                "values": heat_matrix,
            },
        },
        "convergence": {"sizes": sizes, "fd": fd_errors, "fem": fem_errors},
        "checks": {
            "odeFd": fd_error,
            "odeFem": fem_error,
            "methodDifference": difference,
            "leftOde": abs(y_fd[0]),
            "rightOde": abs(right_ode_residual),
            "leftPde": abs(left_residual),
            "rightPde": abs(right_residual),
        },
    }


CACHED_RESULTS: dict | None = None


class VariantHandler(BaseHTTPRequestHandler):
    """Обработчик HTTP-запросов локального веб-сервера."""

    def send_json(self, payload: dict) -> None:
        # Сериализуем числа и массивы в JSON без внешних библиотек.
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        global CACHED_RESULTS
        path = urlparse(self.path).path
        if path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/results":
            if CACHED_RESULTS is None:
                CACHED_RESULTS = calculate_results()
            self.send_json(CACHED_RESULTS)
        elif path == "/api/csv":
            x, _, final_values = variant20.solve_heat_equation(save_history=False)
            lines = ["x_m,u_x_t10"] + [
                f"{xi:.10g},{value:.10g}"
                for xi, value in zip(x, final_values)
            ]
            body = ("\n".join(lines)+"\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", "attachment; filename=variant20_pde_final.csv")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = b"Not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        # Не выводить служебные записи сервера в консоль для чистого интерфейса.
        return


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Локальный веб-интерфейс решения варианта 20"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    server = ThreadingHTTPServer((arguments.host, arguments.port), VariantHandler)
    print(f"Веб-интерфейс открыт на http://{arguments.host}:{arguments.port}")
    print("Для остановки нажмите Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
