import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const workspaceDir="F:\\heatdraft local";
const SOURCE=path.join(workspaceDir,"output","Thesis_Landscape_Automation_and_Gated_Equations_v8.pptx");
const FINAL=path.join(workspaceDir,"output","Thesis_Removal_Rate_Automation_v9.pptx");
const TMP=path.join(workspaceDir,".codex-pptx");
const SKILL="C:\\Users\\Lenovo\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.909.12148\\skills\\presentations";
const PY="C:\\Users\\Lenovo\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe";
const {resolvePresentationFont,finalizePresentation}=await import(pathToFileURL(path.join(SKILL,"container_tools/artifact_tool_utils.mjs")).href);
const font=resolvePresentationFont({fontFamily:"Aptos",availableFonts:["Aptos"]});
const deck=await PresentationFile.importPptx(await FileBlob.load(SOURCE));
const C={navy:"#102A43",blue:"#2563A8",teal:"#159A9C",pale:"#EEF5FA",ink:"#243B53",muted:"#627D98",white:"#FFFFFF",gold:"#F2B84B",red:"#C65A46",line:"#B8C9D8",green:"#2E8B70",purple:"#7257A8"};
function rect(s,x,y,w,h,fill,r=0,line="none"){return s.shapes.add({geometry:r?"roundRect":"rect",position:{left:x,top:y,width:w,height:h},fill,line:{fill:line,width:line==="none"?0:1}})}
function txt(s,t,x,y,w,h,z=22,c=C.ink,b=false,a="left"){const q=s.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});q.text=t;q.text.style={typeface:font,fontSize:z,color:c,bold:b,autoFit:"shrinkText",verticalAlignment:"middle",textAlign:a};return q}
function line(s,x1,y1,x2,y2,c=C.line,w=2){return s.shapes.add({geometry:"line",position:{left:x1,top:y1,width:x2-x1,height:y2-y1},fill:"none",line:{fill:c,width:w}})}
function title(s,n,h,sub){txt(s,String(n).padStart(2,"0"),58,38,55,32,15,C.teal,true);txt(s,h,118,30,1090,48,31,C.navy,true);txt(s,sub,118,78,1080,38,17,C.muted);line(s,58,126,1222,126,C.line,1)}
function footer(s,t){line(s,58,678,1222,678,C.line,1);txt(s,t,58,684,1080,20,10,C.muted);txt(s,"THESIS OVERVIEW",1135,684,87,20,10,C.teal,true,"right")}

// Slide 5: automated preparation
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,5,"Automated data preparation for removal-rate prediction","The workflow converts a user selection or experimental record into a validated, equation-ready input state without manual descriptor calculation.");
 const steps=[
  ["01","Receive inputs","Contaminant or SMILES, membrane identity, pressure, pH, concentration and time"],
  ["02","Validate identity","Canonicalize the structure; compare supplied and structure-derived molecular weight"],
  ["03","Generate descriptors","Calculate molecular weight, LogP, TPSA, H-bond counts, size and geometry from SMILES"],
  ["04","Resolve conditions","Determine effective charge and LogD; infer missing membrane or solution parameters with confidence"],
  ["05","Standardize state","Convert units once, enforce physical bounds and record the source of every parameter"],
  ["06","Send to engine","Create the fixed feature schema used by the gated physics and coupled ML calculation"]
 ];
 let y=150;
 for(let i=0;i<steps.length;i++){
  const [n,h,d]=steps[i];
  rect(s,62,y,1158,70,i===5?"#E7F6F3":(i%2===0?C.pale:"#F7F5FB"),7,"#D3E0E8");
  txt(s,n,82,y+17,42,25,14,i===5?C.green:C.teal,true);
  txt(s,h,140,y+10,220,26,18,C.navy,true);
  txt(s,d,372,y+9,760,48,16,C.ink,false);
  y+=83;
 }
 footer(s,"Internal sources: heatdraft pipeline, parameter resolution module, and independent gated simulator documentation.");
 s.speakerNotes.textFrame.setText(`Slide 5 speaker notes\n\nThe project automates the preparation work that would otherwise require several manual steps. A user can select a known contaminant and membrane or provide a molecular structure and operating conditions.\n\nThe identity guard canonicalizes SMILES and checks whether the supplied molecular weight agrees with the structure-derived value. Material conflicts are quarantined before fitting or prediction.\n\nRDKit generates fixed molecular descriptors from structure, including molecular weight, LogP, topological polar surface area, hydrogen-bond counts and geometric features. The workflow resolves pH-dependent effective charge once. It distinguishes an already effective charge from a nominal charge that requires pKa and pH speciation.\n\nWhen required inputs remain unavailable, the configured inference policy uses deterministic relations, fitted estimators or bounded physical priors. Each inferred parameter carries a source, confidence and uncertainty range.\n\nThe final preparation stage converts units at the system boundary, applies physical range checks and writes a fixed feature schema. The same validated state feeds the physics equations, mechanism gates and coupled parameter model.\n\nInternal sources:\nF:/heatdraft local/src/heatdraft_pipeline.py\nF:/heatdraft local/src/parameter_resolution.py\nF:/heatdraft local/docs/Missing_Parameter_Inference.md\nF:/heatdraft local/docs/Independent_Gated_Hybrid_Simulator.md`);
}

// Slide 6: scope and split
{
 const s=deck.slides.add();s.background.fill=C.white;
 title(s,6,"Dataset scope and leakage-resistant validation","The study starts with 1,501 usable structure–target rows, removes identity conflicts, then separates molecules across training, validation and holdout cohorts.");
 // Dataset funnel
 txt(s,"DATA QUALITY GATE",62,150,280,26,16,C.teal,true);
 txt(s,"1,501",62,181,150,52,38,C.navy,true);
 txt(s,"rows with usable molecular structure and measured removal rate",62,231,270,55,17,C.ink);
 line(s,352,170,352,305,C.line,1);
 txt(s,"−59",385,181,120,52,38,C.red,true);
 txt(s,"SMILES-derived molecular weight conflicts excluded",385,231,245,55,17,C.ink);
 line(s,650,170,650,305,C.line,1);
 txt(s,"1,442",684,181,150,52,38,C.green,true);
 txt(s,"eligible rows retained for model development and internal evaluation",684,231,270,55,17,C.ink);
 rect(s,990,166,230,125,"#FFF8E8",8,"#EAC66B");
 txt(s,"Why this matters",1010,178,190,25,16,"#9A6812",true);
 txt(s,"Identity errors would generate incorrect descriptors and corrupt both the equations and learned relationships.",1010,207,190,66,15,C.ink);
 // proportional split
 txt(s,"MOLECULE-DISJOINT INTERNAL SPLIT",62,330,470,26,16,C.teal,true);
 const total=1442, barX=62, barY=372, barW=1158, barH=68;
 const vals=[780,293,369], colors=[C.blue,C.purple,C.teal], labels=["Training","Validation","Holdout"], mols=["108 molecules","36 molecules","36 molecules"];
 let x=barX;
 for(let i=0;i<3;i++){const w=barW*vals[i]/total;rect(s,x,barY,w,barH,colors[i],0,colors[i]);txt(s,`${labels[i]}\n${vals[i]} rows`,x+8,barY+8,w-16,50,17,C.white,true,"center");x+=w}
 // cohort explanations
 const ex=[
  ["Training","780 rows · 54.1%","Physics calibration and coupled-model fitting"],
  ["Validation","293 rows · 20.3%","Architecture and gate-strength selection"],
  ["Untouched holdout","369 rows · 25.6%","Final internal generalization test"]
 ];
 const exx=[62,454,846];
 for(let i=0;i<3;i++){txt(s,ex[i][0],exx[i],468,340,25,18,colors[i],true);txt(s,ex[i][1],exx[i],496,340,22,15,C.navy,true);txt(s,ex[i][2],exx[i],524,340,48,15,C.ink)}
 rect(s,62,598,1158,55,C.pale,7,"#CDDCE6");
 txt(s,"Validation rule",82,611,150,24,16,C.blue,true);
 txt(s,"A canonical molecule appears in only one internal cohort. The external PFAS corpus remains separate from fitting and model selection.",238,607,950,32,16,C.ink);
 footer(s,"Internal source: Independent Condition-Gated Hybrid Membrane Simulator, data scope and validation definitions.");
 s.speakerNotes.textFrame.setText(`Slide 6 speaker notes\n\nThe source workbook contains 1,501 rows with both a usable molecular structure and a measured removal target. The identity guard excludes 59 rows because molecular weight calculated from SMILES conflicts materially with the supplied molecular weight. This leaves 1,442 eligible rows.\n\nThe internal dataset uses a molecule-disjoint split rather than a random row split. Training contains 780 rows from 108 unique molecules. Validation contains 293 rows from 36 different molecules. The untouched holdout contains 369 rows from another 36 molecules.\n\nThis split prevents the same canonical contaminant from appearing in both fitting and internal evaluation. It therefore tests transfer to unseen molecules more rigorously than a random row split. Membranes can still appear across cohorts, so the study does not yet claim membrane-disjoint generalization.\n\nThe external PFAS corpus remains outside model fitting and model selection. It provides a separate transfer test and should remain untouched if later PFAS-specific model development occurs.\n\nInternal source:\nF:/heatdraft local/docs/Independent_Gated_Hybrid_Simulator.md`);
}

const staging=path.join(workspaceDir,".codex-finalizer");await fs.mkdir(staging,{recursive:true});
const candidate=path.join(staging,"thesis_v9_candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidate);
for(let i=4;i<6;i++){const slide=deck.slides.items[i];const png=await deck.export({slide,format:"png",scale:1});await fs.writeFile(path.join(TMP,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()))}
await finalizePresentation({explicitTotalSlideCount:6,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],workspaceDir,candidatePath:candidate,finalPath:FINAL,pythonExecutable:PY,integrityValidatorPath:path.join(SKILL,"container_tools/inspect_presentation_package_integrity.py"),layoutValidatorPath:path.join(SKILL,"container_tools/inspect_presentation_layout_geometry.py"),layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit"],fontPolicy:{basis:"design",families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(staging,"thesis_v9b.validation.json")});
console.log(FINAL);
