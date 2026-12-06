# -*- coding: utf-8 -*-
"""生成交互核对/修正页 out/edit_<名>.html。

原图上叠加可点击格点(初始=识别结果),点击循环 空→黑→白→空,
一键导出修正后的 JSON / SGF。用于人工确认并修正自动识别残差。

用法: uv run python scripts/make_edit.py [图片…]
默认处理 data/pages/1.jpg ~ 10.jpg。
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from go_board_recognizer import imread_unicode, recognize_file  # noqa: E402

HTML = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>棋谱核对修正 __TITLE__</title><style>
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}
h1{font-size:18px} .bar{margin:8px 0}
button{padding:6px 12px;margin-right:8px;cursor:pointer}
.wrap{display:flex;flex-wrap:wrap;gap:18px}
.dg{background:#fff;border:1px solid #ddd;padding:8px}
.dg h3{font-size:13px;margin:0 0 6px}
.box{position:relative;display:inline-block}
.box img{display:block;image-rendering:pixelated}
svg{position:absolute;left:0;top:0}
circle{cursor:pointer}
.hint{font-size:12px;color:#666;margin:6px 0}
.ops button{padding:1px 5px;font-size:11px;margin-right:2px}
</style></head><body>
<h1>棋谱核对修正 · __TITLE__</h1>
<div class="hint">点击交叉点循环:空 → 黑 → 白 → 空;<b>Shift+点击</b> 直接切换白子(空↔白)。初始为自动识别结果;<b style="color:#0a0">绿点=空</b>、<b style="color:#e00">红圈=黑子</b>、<b style="color:#06f">蓝圈=白子</b>。改完点导出。</div>
<div class="bar"><button onclick="expJSON()">导出修正 JSON</button><button onclick="expSGF()">导出修正 SGF(每图)</button><button onclick="resetAll()">重置为识别结果</button></div>
<div class="wrap" id="wrap"></div>
<script>
const DATA = __DATA__;
const COLS="ABCDEFGHJKLMNOPQRST";
const state = DATA.diagrams.map(d=>d.matrix.map(r=>r.slice()));
function cellSize(d){ return d.bbox[2]/d.size[0]; }
function render(){
  const wrap=document.getElementById('wrap'); wrap.innerHTML='';
  DATA.diagrams.forEach((d,di)=>{
    const nx=d.size[0], ny=d.size[1];
    const cell=cellSize(d), margin=0.5*cell, scale=2;
    const w=d.bbox[2]*scale, h=d.bbox[3]*scale;
    const div=document.createElement('div'); div.className='dg';
    div.innerHTML=`<h3>#${d.index} ${nx}×${ny} <span id="cnt${di}"></span>
      <span class="ops">
      <button onclick="addLine(${di},1,0)">+上行</button><button onclick="delLine(${di},1,0)">-上行</button>
      <button onclick="addLine(${di},1,1)">+下行</button><button onclick="delLine(${di},1,1)">-下行</button>
      <button onclick="addLine(${di},0,0)">+左列</button><button onclick="delLine(${di},0,0)">-左列</button>
      <button onclick="addLine(${di},0,1)">+右列</button><button onclick="delLine(${di},0,1)">-右列</button>
      </span></h3>`;
    const box=document.createElement('div'); box.className='box';
    const img=document.createElement('img'); img.src=d.img; img.width=w; img.height=h;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('width',w); svg.setAttribute('height',h);
    const gx=d.grid?d.grid[0]:null, gy=d.grid?d.grid[1]:null;
    for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
      const cx=(gx?gx[i]:margin+i*cell)*scale, cy=(gy?gy[j]:margin+j*cell)*scale;
      const c=document.createElementNS('http://www.w3.org/2000/svg','circle');
      c.setAttribute('cx',cx); c.setAttribute('cy',cy); c.setAttribute('r',0.42*cell*scale);
      c.dataset.di=di; c.dataset.i=i; c.dataset.j=j;
      c.onclick=(e)=>{ const s=state[di];
        if(e.shiftKey){ s[j][i] = (s[j][i]===2?0:2); }   // Shift+点击:直接切换白子
        else { s[j][i]=(s[j][i]+1)%3; }                  // 普通点击:循环 空→黑→白
        paint(di); };
      svg.appendChild(c);
    }
    box.appendChild(img); box.appendChild(svg); div.appendChild(box); wrap.appendChild(div);
    paint(di);
  });
}
function paint(di){
  const d=DATA.diagrams[di], s=state[di];
  const svg=document.querySelectorAll('.dg')[di].querySelector('svg');
  svg.querySelectorAll('circle').forEach(c=>{
    const v=s[+c.dataset.j][+c.dataset.i];
    // 高对比小圆环(不填充,不盖住底图):黑子=红环、白子=蓝环、空=绿点
    if(v===1){c.setAttribute('fill','none');c.setAttribute('stroke','#e00');c.setAttribute('fill-opacity','1');}
    else if(v===2){c.setAttribute('fill','none');c.setAttribute('stroke','#06f');c.setAttribute('fill-opacity','1');}
    else {c.setAttribute('fill','#0a0');c.setAttribute('stroke','none');c.setAttribute('fill-opacity','0.5');}
    c.setAttribute('stroke-width','2.5');
    if(v===0)c.setAttribute('r',3); else c.setAttribute('r',0.30*cellSize(d)*2);
  });
  let b=0,w=0; s.forEach(r=>r.forEach(v=>{if(v===1)b++;if(v===2)w++;}));
  document.getElementById('cnt'+di).textContent=`黑${b} 白${w}`;
}
function gridStep(d,axis){
  const g=d.grid&&d.grid[axis];
  if(g&&g.length>1)return g[1]-g[0];
  return d.bbox[axis===0?2:3]/d.size[axis];
}
function addLine(di,axis,side){
  const d=DATA.diagrams[di], s=state[di], step=gridStep(d,axis);
  if(axis===1){
    const row=new Array(d.size[0]).fill(0);
    if(side===0){s.unshift(row); d.grid[1].unshift(d.grid[1][0]-step);}
    else {s.push(row); d.grid[1].push(d.grid[1][d.grid[1].length-1]+step);}
    d.size[1]++;
  } else {
    for(const r of s){ if(side===0)r.unshift(0); else r.push(0); }
    if(side===0)d.grid[0].unshift(d.grid[0][0]-step);
    else d.grid[0].push(d.grid[0][d.grid[0].length-1]+step);
    d.size[0]++;
  }
  render();
}
function delLine(di,axis,side){
  const d=DATA.diagrams[di], s=state[di];
  if(axis===1){
    if(d.size[1]<=1)return;
    if(side===0){s.shift(); d.grid[1].shift();} else {s.pop(); d.grid[1].pop();}
    d.size[1]--;
  } else {
    if(d.size[0]<=1)return;
    for(const r of s){ if(side===0)r.shift(); else r.pop(); }
    if(side===0)d.grid[0].shift(); else d.grid[0].pop();
    d.size[0]--;
  }
  render();
}
function coords(d,s){
  const nx=d.size[0],ny=d.size[1],B=[],W=[];
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const lab=COLS[i]+(ny-j);
    if(s[j][i]===1)B.push(lab); if(s[j][i]===2)W.push(lab);
  } return {B,W};
}
function sgf(d,s){
  const nx=d.size[0],ny=d.size[1];let ab='',aw='';
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const t=String.fromCharCode(97+i)+String.fromCharCode(97+j);
    if(s[j][i]===1)ab+=`[${t}]`; if(s[j][i]===2)aw+=`[${t}]`;
  }
  const sz=nx===ny?`${nx}`:`${nx}:${ny}`;
  return `(;GM[1]FF[4]CA[UTF-8]SZ[${sz}]`+(ab?`AB${ab}`:'')+(aw?`AW${aw}`:'')+')';
}
function dl(name,text){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([text],{type:'application/octet-stream'}));
  a.download=name; a.click();
}
function expJSON(){
  const out={diagrams:DATA.diagrams.map((d,di)=>{
    const s=state[di],{B,W}=coords(d,s);
    return {index:d.index,size:d.size,bbox:d.bbox,black:B,white:W,
            black_count:B.length,white_count:W.length,matrix:s,sgf:sgf(d,s)};
  })};
  dl('__TITLE___corrected.json',JSON.stringify(out,null,2));
}
function expSGF(){
  DATA.diagrams.forEach((d,di)=>dl(`__TITLE___${d.index}.sgf`,sgf(d,state[di])+'\\n'));
}
function resetAll(){ DATA.diagrams.forEach((d,di)=>state[di]=d.matrix.map(r=>r.slice())); render(); }
render();
</script></body></html>
"""


def main(paths: list[str]) -> int:
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    for p in paths:
        img = imread_unicode(p)
        res = recognize_file(p)
        diagrams = []
        for d in res["diagrams"]:
            if "matrix" not in d:
                continue
            x, y, w, h = d["bbox"]
            crop = img[y : y + h, x : x + w]
            ok, buf = cv2.imencode(".png", crop)
            b64 = base64.b64encode(buf.tobytes()).decode()
            diagrams.append({
                "index": d["index"], "size": d["size"], "bbox": d["bbox"],
                "matrix": d["matrix"], "grid": d.get("grid"),
                "img": f"data:image/png;base64,{b64}",
            })
        data = {"diagrams": diagrams}
        html = HTML.replace("__DATA__", json.dumps(data)).replace("__TITLE__", Path(p).stem)
        dst = out / f"edit_{Path(p).stem}.html"
        dst.write_text(html, encoding="utf-8")
        print(f"{p}: {len(diagrams)} 图 -> {dst}")
    return 0


if __name__ == "__main__":
    default = [str(ROOT / "data" / "pages" / f"{p}.jpg") for p in range(1, 11)]
    sys.exit(main(sys.argv[1:] or default))