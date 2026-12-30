const ink='#042732',pink='#ff5a89',mint='#55efce',cream='#fff0c8',shade='#c12761'
module.exports=t=>{
 const T=(t%1)*Math.PI*2,S=Math.sin,C=Math.cos,
 N=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join(''),
 p=(d,c,w=0,k=ink)=>`<path d="${d}" fill="${c}" stroke="${k}" stroke-width="${w}"/>`,
 l=(d,c,w)=>p(d,'none',w,c),
 e=(x,y,a,b,c,w=0)=>`<ellipse cx="${x}" cy="${y}" rx="${a}" ry="${b}" fill="${c}" stroke="${ink}" stroke-width="${w}"/>`,
 g=(x,y,d,a=0,z=1)=>`<g transform="translate(${x} ${y}) rotate(${a}) scale(${z})">${d}</g>`,
 star=(x,y,r,k,c=cream)=>g(x,y,p('M-25 0Q-2 -2 0 -35Q2 -2 25 0Q2 2 0 35Q-2 2 -25 0',c),10*S(T+k),r*(.8+.2*S(3*T+k))),
 bubble=(x,y,s,c)=>{
  let A=(1+s*S(2*T+.6))/2, body='M-42 81Q-136 72 -136 0Q-136 -85 0 -85Q136 -85 136 0Q136 67 56 80L-4 122L9 84Z'
  return g(x,y+9*S(T*s),
   g(1,9,p(body,ink,8),s>0?0:180)+g(0,0,p(body,c,7),s>0?0:180)+
   N(13,i=>{
    let h=2+S(i*Math.PI/12)**1.4*(16+44*(.4+.6*A)*(.5+.5*S(i*2.2+T*9*s))**2)
    return l(`M${(i-6)*15} ${-h}v${2*h}`,ink,10)
   }),s*5+S(2*T)*3,.88+.17*A)
 },
 cap=s=>g(209*s,61,
  p('M-82 -35Q-98 -22 -96 -3V9C-93 66 93 66 96 9V-3Q98 -22 82 -35Z',shade,7)+
  e(0,-7,94,42,pink,5)+e(0,9,95,43,'#ffb3bb',5)+e(0,11,81,34,shade,4)+e(0,14,77,30,pink)+
  e(0,13,9,4,ink)+N(20,i=>{
   let a=i<7?i*2*Math.PI/7:(i-7)*2*Math.PI/13,r=i<7?31:60
   return e(r*C(a),13+r*.4*S(a),6.5,3.8,ink)
  }),-s*20),
 a=43+4*S(T)+1.2*S(6*T),Y=317+14*C(2*T),X=631+10*S(2*T),r=a*Math.PI/180,
 wire=d=>l(d,ink,17)+l(d,pink,9),
 cord=wire(`M${X+272*C(r)} ${Y+272*S(r)} C${X+443*C(r)} ${Y+443*S(r)} 929 679 824 679`)+
 N(17,i=>{
  let h=74+9*S(3*T+i*.5)
  return wire(`M${824-33*i} 679 c-35 0 -52 ${-h} -16.5 ${-h} s19 ${h} -16.5 ${h}`)
 })+
 wire('M263 679 C169 679 157 488 -24 577'),
 handle='M-300 11Q-314 -67 -220 -82Q0 -116 220 -82Q314 -67 300 11L285 33L139 80Q131 67 123 31Q119 13 98 11Q0 3 -98 11Q-119 13 -123 31Q-131 67 -139 80L-285 33Z'
 return `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" stroke-linecap="round" stroke-linejoin="round">
 <defs>
 <pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse">${e(4,4,3,3,ink)}</pattern>
 </defs>
 ${p('M0 0H1280V720H0Z','#08515a')}
 ${g(631,355,e(0,0,590,318,'#10676b')+e(0,0,525,276,'url(#dots)'),-20+3*S(T))}
 ${e(640,342,385,306,'#08515a')}
 ${N(2,i=>g(i?997:283,i?446:238,
 N(5,j=>{
  let d=30+75*j+16*S(T*3-j*.9)
  return l(`M${d*.7} ${-d*.65}Q${1.25*d} 0 ${d*.7} ${d*.65}`,'#29898a',6+4*C(T*3-j*.9))
 }),i?12:192))}
 ${star(292,395,1,1)}${star(670,82,.6,3)}${star(969,311,1.3,4)}${star(1028,255,.55,2,pink)}${star(634,527,.7,1,mint)}${star(336,81,.55,0,mint)}
 ${cord}${N(18,i=>l(`M${816-33*i} 678 l8 1 h9`,pink,8))}
 ${bubble(812,159,1,mint)}
 ${bubble(462,456,-1,cream)}
 ${g(X,Y,
 p('M264 -16H340V18H264Z',shade,7)+N(4,i=>l(`M${303+10*i} -16v33`,ink,5))+
 g(5,10,p(handle,ink,9))+
 p(handle,pink,8)+
 p('M-292 16Q-268 -25 -181 -31Q-50 -43 78 -34Q136 -32 141 8C153 49 205 -36 299 1L286 31L142 78Q131 54 126 27Q122 11 99 8Q0 0 -99 8Q-123 10 -127 29L-141 76Z',shade)+
 p('M-289 17Q-257 -26 -143 -31Q-194 -21 -171 42L-240 42ZM169 22Q215 -27 297 0L260 30Z','url(#dots)')+
 l('M-277 -27Q-252 -63 -161 -64Q-27 -82 150 -68','#ffb3bb',17)+
 l('M-264 -38Q-237 -57 -189 -59M-155 -65L-112 -69M227 -60Q266 -51 273 -24',cream,8)+
 cap(-1)+cap(1),a)}
 </svg>`
}
module.exports.colors=[ink,pink,mint,cream]
module.exports.alt='A pink telephone receiver bobs on its coiled cord as mint and cream speech bubbles trade pulsing sound waves against a deep teal background.'
