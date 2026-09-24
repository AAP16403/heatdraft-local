import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {FileBlob,PresentationFile} from "@oai/artifact-tool";
const workspace="F:\\heatdraft local", SOURCE=path.join(workspace,"output","Thesis_Removal_Rate_Automation_v9.pptx"), FINAL=path.join(workspace,"output","Thesis_Removal_Rate_Automation_Complete_v10.pptx"), TMP=path.join(workspace,".codex-pptx"), SKILL="C:\\Users\\Lenovo\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.909.12148\\skills\\presentations", PY="C:\\Users\\Lenovo\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe";
const {resolvePresentationFont,finalizePresentation}=await import(pathToFileURL(path.join(SKILL,"container_tools/artifact_tool_utils.mjs")).href);
const font=resolvePresentationFont({fontFamily:"Aptos",availableFonts:["Aptos"]});
const deck=await PresentationFile.importPptx(await FileBlob.load(SOURCE));
const C={navy:"#102A43",blue:"#2563A8",teal:"#159A9C",pale:"#EEF5FA",ink:"#243B53",muted:"#627D98",white:"#FFFFFF",gold:"#F2B84B",red:"#C65A46",line:"#B8C9D8",green:"#2E8B70",purple:"#7257A8",orange:"#D9822B"};
function rect(s,x,y,w,h,fill,r=0,ln="none"){return s.shapes.add({geometry:r?"roundRect":"rect",position:{left:x,top:y,width:w,height:h},fill,line:{fill:ln,width:ln==="none"?0:1}})}
function txt(s,t,x,y,w,h,z=22,c=C.ink,b=false,a="left"){const q=s.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});q.text=t;q.text.style={typeface:font,fontSize:z,color:c,bold:b,autoFit:"shrinkText",verticalAlignment:"middle",textAlign:a};return q}
function line(s,x1,y1,x2,y2,c=C.line,w=2){return s.shapes.add({geometry:"line",position:{left:x1,top:y1,width:x2-x1,height:y2-y1},fill:"none",line:{fill:c,width:w}})}
function title(s,n,h,sub){txt(s,String(n).padStart(2,"0"),58,38,55,32,15,C.teal,true);txt(s,h,118,30,1090,48,31,C.navy,true);txt(s,sub,118,78,1080,38,17,C.muted);line(s,58,126,1222,126,C.line,1)}
function footer(s,t){line(s,58,678,1222,678,C.line,1);txt(s,t,58,684,1080,20,10,C.muted);txt(s,"THESIS OVERVIEW",1135,684,87,20,10,C.teal,true,"right")}
function metric(s,x,y,w,label,value,color=C.blue,note=""){txt(s,label,x,y,w,24,15,C.muted,true);txt(s,value,x,y+24,w,45,30,color,true);if(note)txt(s,note,x,y+68,w,34,13,C.muted)}

// 7 Model development
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,7,"Development of the coupled physics–ML model","Validation selected a bounded multi-output model that changes equation parameters rather than adding an unrestricted correction to the final removal rate.");
 const flow=[
  ["1","Base equation error","Calculate observed removal minus the base physics prediction"],
  ["2","Sensitivity targets","Perturb each physical parameter and measure its local effect on removal"],
  ["3","Parameter learner","Train Extra Trees to predict minimum-movement changes for 13 named parameters"],
  ["4","Confidence coupling","Attenuate changes using domain, completeness, mechanism-clash and structure gates"],
  ["5","Equation rerun","Apply bounded parameters and rerun the complete physical dependency graph"]
 ];
 let y=158;
 for(let i=0;i<flow.length;i++){const [n,h,d]=flow[i];rect(s,62,y,720,78,i===4?"#E7F6F3":(i%2?"#F7F5FB":C.pale),7,"#D3E0E8");rect(s,80,y+19,38,38,i===4?C.teal:C.navy,19,i===4?C.teal:C.navy);txt(s,n,80,y+19,38,38,15,C.white,true,"center");txt(s,h,140,y+8,200,28,18,C.navy,true);txt(s,d,350,y+9,405,50,15,C.ink);y+=91}
 line(s,820,150,820,628,C.line,1);
 txt(s,"Validation-selected configuration",856,154,340,28,18,C.teal,true);
 metric(s,856,205,155,"Candidates tested","64",C.blue,"on 293 validation rows");
 metric(s,1040,205,165,"Parameter outputs","13",C.purple,"all physically named");
 metric(s,856,320,155,"Coupling strength","1.0",C.teal,"selected by validation");
 metric(s,1040,320,165,"Log-movement limit","±1.0",C.orange,"before confidence and bounds");
 rect(s,856,450,350,138,"#FFF8E8",8,"#EAC66B");
 txt(s,"Key architectural constraint",876,466,310,25,16,"#9A6812",true);
 txt(s,"Machine learning has no direct path to the final removal rate. Every learned change must alter a named parameter and propagate through the equations.",876,497,305,72,16,C.ink);
 footer(s,"Internal source: Coupled Physics–ML Hybrid V3, model development and validation selection.");
 s.speakerNotes.textFrame.setText(`Slide 7 speaker notes\n\nThe coupled model trains machine learning against parameter movements rather than directly against final rejection. For every fitting row, the trainer first measures the error of the base physics prediction. It then perturbs each of the 13 coupled equation parameters to estimate local sensitivity.\n\nA regularized minimum-movement solution distributes the required correction toward parameters that can actually affect the local prediction. Parameters with no local sensitivity receive little or no target movement.\n\nSixty-four candidate configurations were compared on the 293-row validation cohort. Validation selected Extra Trees multi-output regression, rejection-band-balanced sample weighting, coupling strength 1.0 and a maximum absolute log movement of 1.0.\n\nAt runtime, the predicted parameter movements pass through the coupling-confidence gate and the original physical bounds. The complete equation graph then runs again. The saved runtime explicitly states no_additive_residual equals true.\n\nInternal source:\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md`);
}

// 8 Internal results
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,8,"Internal molecule-disjoint holdout results","Coupled V3 improves the base equations and nearly removes systematic bias, but the saved legacy predictor still has the lowest aggregate MAE.");
 const headers=["Metric","Base physics","Coupled V3","Residual V2","Saved legacy"];
 const rows=[
  ["MAE","13.20","12.29","12.68","10.55"],
  ["RMSE","19.59","17.40","17.26","18.53"],
  ["Bias","+2.86","−0.15","−5.19","+7.03"],
  ["R²","0.355","0.491","0.499","0.423"],
  ["Within ±20 points","78.05%","78.05%","76.42%","84.55%"]
 ];
 const x=[62,330,540,750,960], w=[268,210,210,210,260], y0=164, rh=63;
 for(let j=0;j<headers.length;j++){rect(s,x[j],y0,w[j],48,j===2?C.teal:C.navy,0,j===2?C.teal:C.navy);txt(s,headers[j],x[j]+10,y0+8,w[j]-20,32,16,C.white,true,j?"center":"left")}
 for(let i=0;i<rows.length;i++){const y=y0+48+i*rh;for(let j=0;j<5;j++){rect(s,x[j],y,w[j],rh,i%2?"#F7F5FB":C.pale,0,C.white);txt(s,rows[i][j],x[j]+10,y+10,w[j]-20,42,j===0?16:18,j===2?C.teal:C.ink,j===0||j===2,j?"center":"left")}}
 rect(s,62,548,1158,99,"#E7F6F3",8,"#B8DDD2");
 txt(s,"What improved",82,562,170,25,17,C.green,true);
 txt(s,"MAE improves by 0.91 points versus base physics. Bias falls from +2.86 to −0.15, and R² rises from 0.355 to 0.491.",250,556,560,50,16,C.ink);
 txt(s,"Decision",836,562,100,25,17,C.orange,true);
 txt(s,"Retain as the transparent research architecture; promotion remains false until accuracy improves against the operational baseline.",936,556,260,64,15,C.ink);
 footer(s,"Holdout: 369 rows from 36 molecules absent from training and validation. Metrics use rejection percentage-point units.");
 s.speakerNotes.textFrame.setText(`Slide 8 speaker notes\n\nThe final internal evaluation uses 369 rows from 36 molecules that did not appear in training or validation. Coupled V3 reduces MAE from 13.20 for base physics to 12.29 and reduces RMSE from 19.59 to 17.40.\n\nIts strongest result is bias. The base equations overpredict by 2.86 points on average, while Coupled V3 bias is almost zero at minus 0.15 points. R-squared improves from 0.355 to 0.491.\n\nThe separate residual model achieves a slightly better RMSE and R-squared, but it has a direct additive correction and a negative bias of 5.19 points. Coupled V3 accepts slightly less direct correction in exchange for equation consistency.\n\nThe saved legacy hybrid still achieves the best aggregate MAE and within-20 rate. Because the new architecture does not yet beat that operational baseline, the formal promotion decision remains false.\n\nInternal source:\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md`);
}

// 9 External validation
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,9,"External validation provides two levels of evidence","A small coupled-model transfer check tests the current architecture, while a larger PFAS corpus stress-tests the broader automated prediction workflow.");
 rect(s,62,158,536,438,C.pale,10,"#CEDCE6");
 txt(s,"Current coupled V3 transfer check",84,176,490,32,21,C.navy,true);
 txt(s,"16 external rows",84,216,240,32,17,C.teal,true);
 metric(s,84,260,145,"Base physics MAE","13.80",C.blue);
 metric(s,252,260,145,"Coupled V3 MAE","14.12",C.teal);
 metric(s,420,260,145,"Mean coupling gate","0.285",C.purple);
 line(s,84,370,570,370,C.line,1);
 txt(s,"Interpretation",84,388,140,25,16,C.blue,true);
 txt(s,"Low completeness keeps parameter movement small. Only 4 of 16 rows improve, so this cohort does not support a transfer-accuracy claim.",84,419,470,92,17,C.ink);
 txt(s,"Status: external sample too small for promotion",84,536,470,30,16,C.red,true);

 rect(s,626,158,594,438,"#E7F6F3",10,"#B8DDD2");
 txt(s,"Large PFAS corpus stress test",648,176,540,32,21,C.navy,true);
 txt(s,"2,170 uncensored NF/RO rows",648,216,320,32,17,C.teal,true);
 metric(s,648,260,150,"All-row MAE","10.58",C.green,"production hybrid");
 metric(s,825,260,165,"Complete-input MAE","9.92",C.green,"1,423 rows");
 metric(s,1014,260,170,"Unseen-molecule MAE","11.83",C.orange,"933 rows");
 line(s,648,370,1192,370,C.line,1);
 txt(s,"Interpretation",648,388,140,25,16,C.green,true);
 txt(s,"Performance is useful for high-rejection RO and many NF cases. Low measured rejection remains poorly represented, especially for loose NF and complex water matrices.",648,419,530,92,17,C.ink);
 txt(s,"Status: share with explicit limitations",648,536,530,30,16,C.orange,true);
 footer(s,"Sources: Coupled Physics–ML Hybrid V3 and External Dataset Validation. The two evaluations use different saved hybrid architectures.");
 s.speakerNotes.textFrame.setText(`Slide 9 speaker notes\n\nTwo external evaluations answer different questions and must not be conflated.\n\nThe left side evaluates the current Coupled V3 architecture on 16 external rows. Base physics MAE is 13.80 and coupled MAE is 14.12. The mean coupling gate is only 0.285 because several physical inputs are missing. This appropriately limits model movement, but only four rows improve. The sample is too small for a strong transfer claim.\n\nThe right side summarizes the larger PFAS stress test of the production hybrid workflow. After data-quality processing, 2,170 uncensored NF and RO rows are scoreable. Hybrid MAE is 10.58 overall, 9.92 for the 1,423 rows with complete conditions and 11.83 for 933 molecules unseen in original training.\n\nThis large benchmark supports usefulness in high-rejection systems, especially RO. It also reveals severe errors at low measured rejection. The production hybrid in this benchmark differs from current Coupled V3, so these numbers demonstrate workflow-level evidence rather than direct Coupled V3 performance.\n\nInternal sources:\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md\nF:/heatdraft local/docs/External_Dataset_Validation.md`);
}

// 10 Failure analysis
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,10,"Failure analysis identifies the next equation priorities","Coupled V3 improves low and middle rejection bands, while high-rejection accuracy, membrane specificity and complex charge states remain unresolved.");
 txt(s,"HOLDOUT MAE BY MEASURED REJECTION BAND",62,150,550,26,16,C.teal,true);
 const bands=["0–20%","20–40%","40–60%","60–80%","80–100%"], vals=[39.53,29.73,15.66,12.57,8.66], base=[46.57,39.02,23.15,14.78,7.64], ys=[200,266,332,398,464];
 const max=50;
 for(let i=0;i<5;i++){txt(s,bands[i],62,ys[i],90,28,15,C.ink,true);rect(s,160,ys[i]+3,420*base[i]/max,19,"#D4E2EE",0,"#D4E2EE");rect(s,160,ys[i]+25,420*vals[i]/max,19,i===4?C.orange:C.teal,0,i===4?C.orange:C.teal);txt(s,base[i].toFixed(2),590,ys[i],55,20,13,C.muted,false,"right");txt(s,vals[i].toFixed(2),590,ys[i]+22,55,20,14,i===4?C.orange:C.teal,true,"right")}
 txt(s,"Base physics",160,535,110,22,13,C.muted,true);rect(s,270,541,28,8,"#D4E2EE");txt(s,"Coupled V3",320,535,115,22,13,C.teal,true);rect(s,435,541,28,8,C.teal);
 line(s,676,150,676,604,C.line,1);
 txt(s,"PRIORITY LIMITATIONS",712,150,450,26,16,C.teal,true);
 const lims=[
  ["High-rejection tradeoff","The 80–100% band worsens from 7.64 to 8.66 MAE and contains 260 of 369 holdout rows."],
  ["Membrane-specific state","A global parameter model does not transfer uniformly across Desal51HL, UTC70 and other membrane chemistries."],
  ["Charge representation","Scalar net charge underrepresents zwitterions and distributed charge, including tryptophan-like molecules."],
  ["Water-matrix coverage","Ionic strength, dissolved organic matter, fouling and measured pore radius remain incomplete in external data."]
 ];
 let y=193;for(let i=0;i<lims.length;i++){txt(s,String(i+1).padStart(2,"0"),712,y,38,24,14,i===0?C.orange:C.teal,true);txt(s,lims[i][0],760,y-3,410,27,17,C.navy,true);txt(s,lims[i][1],760,y+26,410,58,15,C.ink);y+=101}
 rect(s,712,598,468,48,"#FFF8E8",7,"#EAC66B");txt(s,"Next focus",730,607,105,24,16,"#9A6812",true);txt(s,"Improve equations and validation coverage before increasing ML freedom.",842,604,320,30,15,C.ink);
 footer(s,"Internal source: Coupled Physics–ML Hybrid V3, rejection-band and failure diagnostics.");
 s.speakerNotes.textFrame.setText(`Slide 10 speaker notes\n\nCoupled V3 improves every holdout band below 80 percent rejection. The largest gains occur in the 0 to 20 and 20 to 40 percent bands, where base physics had severe overprediction.\n\nThe dominant 80 to 100 percent band contains 260 of 369 holdout rows and worsens by 1.02 MAE points. This high-band degradation offsets approximately 79 percent of the net improvement created in the lower bands.\n\nFailures vary by membrane and compound. Desal51HL and UTC70 worsen, showing that one global parameter model does not transfer uniformly across membrane chemistry. Tryptophan and other zwitterionic or ionizable compounds expose the limitations of a single scalar charge.\n\nExternal PFAS errors also indicate missing matrix information, including ionic strength, dissolved organic matter, fouling state and measured pore radius. These findings guide the next work toward better physical state representation and stronger validation rather than simply allowing larger learned corrections.\n\nInternal source:\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md`);
}

// 11 Application workflow
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,11,"Automated application workflow","The research code has been connected to a user-facing process that turns a contaminant–membrane selection into a removal-rate prediction and supporting evidence.");
 const stages=[
  ["USER INPUT","Select contaminant and membrane; optionally enter pressure, pH, concentration and time",C.blue],
  ["DATA RESOLUTION","Load profiles, validate the selection and resolve the physical parameters required by the engine",C.purple],
  ["PREDICTION","Run the local backend, gated equation graph and coupled parameter model",C.teal],
  ["RESULT","Return predicted removal %, confidence, resolved properties and matching experiments",C.green]
 ];
 const xs=[62,350,638,926];
 for(let i=0;i<4;i++){const [h,d,col]=stages[i];rect(s,xs[i],174,244,344,i===3?"#E7F6F3":(i%2?"#F7F5FB":C.pale),10,"#CEDCE6");rect(s,xs[i],174,244,8,col,4,col);txt(s,String(i+1).padStart(2,"0"),xs[i]+22,196,42,24,14,col,true);txt(s,h,xs[i]+22,230,200,30,18,C.navy,true);line(s,xs[i]+22,272,xs[i]+220,272,C.line,1);txt(s,d,xs[i]+22,292,198,150,17,C.ink);if(i<3){line(s,xs[i]+244,346,xs[i]+288,346,C.teal,3);txt(s,"›",xs[i]+251,327,28,34,27,C.teal,true,"center")}}
 rect(s,62,550,1108,84,"#FFF8E8",8,"#EAC66B");txt(s,"Current operating boundary",84,567,230,25,16,"#9A6812",true);txt(s,"The interface depends on the local prediction backend. Confidence describes input and domain support; it is not the probability that the prediction is correct.",320,559,820,50,16,C.ink);
 footer(s,"Internal sources: app interface, local prediction server and coupled runtime contract.");
 s.speakerNotes.textFrame.setText(`Slide 11 speaker notes\n\nThe application exposes the automation developed in this thesis. A user selects a contaminant and membrane and may provide pressure, pH, initial concentration and measurement time. At least one of contaminant or membrane must be selected.\n\nThe application loads the relevant profiles and passes the request to the local prediction backend. The backend resolves the required parameters and evaluates the gated equation and coupled-model workflow.\n\nThe main output is the predicted removal rate as a percentage. The interface can also show confidence, contaminant properties, membrane properties and the most similar experimental records. These supporting fields let the user inspect the basis of the prediction.\n\nThe current application is a research prototype and depends on the local backend. Its confidence label describes the support provided by inputs and domain coverage. It should not be interpreted as a calibrated probability of correctness.\n\nInternal sources:\nF:/heatdraft local/app/index.html\nF:/heatdraft local/app/app.js\nF:/heatdraft local/src/server.py`);
}

// 12 Conclusion
{
 const s=deck.slides.add();s.background.fill=C.navy;
 txt(s,"12",58,38,55,32,15,"#8ED9D5",true);
 txt(s,"Conclusions and next research steps",118,30,1090,48,31,C.white,true);
 txt(s,"The project demonstrates an automated, physically traceable removal-rate workflow; further validation is required before production use.",118,78,1080,38,17,"#C7D8E8");
 line(s,58,126,1222,126,"#43627D",1);
 txt(s,"WHAT HAS BEEN ACHIEVED",62,158,510,28,16,"#8ED9D5",true);
 const done=[
  "Automated input validation, descriptor generation and missing-parameter resolution",
  "Sequential condition-gated physics with independent passage pathways",
  "Coupled ML that modifies 13 bounded equation parameters and reruns the physics",
  "Molecule-disjoint internal evaluation and independent PFAS stress testing",
  "Traceable outputs linking each prediction to gates, parameters and mechanisms"
 ];
 let y=204;for(let i=0;i<done.length;i++){rect(s,62,y+4,28,28,C.teal,14,C.teal);txt(s,"✓",62,y+4,28,28,15,C.white,true,"center");txt(s,done[i],108,y,488,42,17,C.white);y+=67}
 line(s,636,158,636,595,"#43627D",1);
 txt(s,"NEXT RESEARCH STEPS",676,158,500,28,16,"#F7C96F",true);
 const next=[
  ["1","Represent membrane chemistry, measured pore distributions and defect evidence"],
  ["2","Improve zwitterion, ionization and water-matrix physics"],
  ["3","Run membrane-disjoint and publication-disjoint validation"],
  ["4","Expand external evidence for low-rejection and loose-NF conditions"],
  ["5","Promote the coupled model only after it beats the operational baseline"]
 ];
 y=204;for(const [n,d] of next){txt(s,n,676,y,35,30,16,"#F7C96F",true);txt(s,d,722,y-3,465,44,17,C.white);y+=67}
 rect(s,676,555,500,76,"#183D5A",8,"#43627D");txt(s,"Current decision",696,566,145,24,15,"#F7C96F",true);txt(s,"Research architecture accepted; production promotion remains false.",846,560,310,43,17,C.white,true);
 line(s,58,678,1222,678,"#43627D",1);txt(s,"THESIS OVERVIEW",1100,684,122,20,10,"#8ED9D5",true,"right");
 s.speakerNotes.textFrame.setText(`Slide 12 speaker notes\n\nThis thesis has developed an automated workflow that begins with user or experimental inputs and ends with a predicted membrane removal rate. The workflow validates chemical identity, generates molecular descriptors, resolves missing parameters and runs a condition-gated physical model.\n\nThe current Coupled V3 architecture places machine learning inside the equation graph. It predicts bounded changes to named physical parameters and the complete equations generate the final result. This provides stronger traceability than an additive residual.\n\nMolecule-disjoint testing shows improved base-physics accuracy and almost zero bias. External evaluation identifies useful high-rejection performance as well as important failures in low-rejection NF conditions and incomplete water matrices.\n\nThe next research priorities are better membrane-specific state, improved charge and matrix physics, stronger disjoint validation and broader external coverage. Until the coupled architecture outperforms the operational baseline and its transfer behavior improves, it should remain a transparent research challenger rather than a production replacement.`);
}

const staging=path.join(workspace,".codex-finalizer");await fs.mkdir(staging,{recursive:true});const candidate=path.join(staging,"thesis_complete_v10_candidate.pptx");await (await PresentationFile.exportPptx(deck)).save(candidate);
for(let i=6;i<12;i++){const slide=deck.slides.items[i];const png=await deck.export({slide,format:"png",scale:1});await fs.writeFile(path.join(TMP,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()))}
await finalizePresentation({explicitTotalSlideCount:12,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],workspaceDir:workspace,candidatePath:candidate,finalPath:FINAL,pythonExecutable:PY,integrityValidatorPath:path.join(SKILL,"container_tools/inspect_presentation_package_integrity.py"),layoutValidatorPath:path.join(SKILL,"container_tools/inspect_presentation_layout_geometry.py"),layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit"],fontPolicy:{basis:"design",families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(staging,"thesis_complete_v10.validation.json")});
console.log(FINAL);
