import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "F:\\heatdraft local";
const SKILL_DIR = "C:\\Users\\Lenovo\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.909.12148\\skills\\presentations";
const TMP_DIR = path.join(workspaceDir, ".codex-pptx");
const FINAL_PPTX = path.join(workspaceDir, "output", "Thesis_Landscape_Automation_and_Gated_Equations_v8.pptx");
const RUNTIME_PYTHON = "C:\\Users\\Lenovo\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe";
await fs.mkdir(TMP_DIR, { recursive: true });

const { resolvePresentationFont, finalizePresentation } = await import(pathToFileURL(path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")).href);
const font = resolvePresentationFont({ fontFamily: "Aptos", availableFonts: ["Aptos"] });
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });

const C = { navy:"#102A43", blue:"#2563A8", teal:"#159A9C", cyan:"#DDF4F3", pale:"#EEF5FA", ink:"#243B53", muted:"#627D98", white:"#FFFFFF", gold:"#F2B84B", red:"#C65A46", line:"#B8C9D8", green:"#2E8B70" };

function rect(slide, x,y,w,h, fill, radius=0, line="none") {
  return slide.shapes.add({ geometry: radius ? "roundRect" : "rect", position:{left:x,top:y,width:w,height:h}, fill, line:{fill:line,width:line==="none"?0:1} });
}
function txt(slide, text, x,y,w,h, size=22, color=C.ink, bold=false, align="left") {
  const s = slide.shapes.add({ geometry:"textbox", position:{left:x,top:y,width:w,height:h}, fill:"none", line:{fill:"none",width:0} });
  s.text = text;
  s.text.style = { typeface:font, fontSize:size, color, bold, autoFit:"shrinkText", verticalAlignment:"middle", textAlign:align };
  return s;
}
function line(slide,x1,y1,x2,y2,color=C.line,width=2,dash="solid") {
  return slide.shapes.add({ geometry:"line", position:{left:x1,top:y1,width:x2-x1,height:y2-y1}, fill:"none", line:{fill:color,width,dashStyle:dash} });
}
function title(slide, num, heading, sub) {
  txt(slide, String(num).padStart(2,"0"), 58,38,55,32,15,C.teal,true);
  txt(slide, heading, 118,30,1090,48,31,C.navy,true);
  txt(slide, sub, 118,78,1080,38,17,C.muted,false);
  line(slide,58,126,1222,126,C.line,1);
}
function footer(slide, source) {
  line(slide,58,678,1222,678,C.line,1);
  txt(slide, source, 58,684,1080,20,10,C.muted,false);
  txt(slide, "THESIS OVERVIEW", 1135,684,87,20,10,C.teal,true,"right");
}
const equationDir = path.join(TMP_DIR, "equations");
const equationNames = ["gate","pore","parallel","couple","final","molecular","partition","transport","skk","observed"];
const equationSvgs = Object.fromEntries(await Promise.all(equationNames.map(async n => [n, new Uint8Array(await fs.readFile(path.join(equationDir, `${n}.svg`)))])));
function equation(slide,name,x,y,w,h,alt){
  return slide.images.add({blob:equationSvgs[name],contentType:"image/svg+xml",alt,fit:"contain",position:{left:x,top:y,width:w,height:h}});
}

// Slide 1
{
  const s=deck.slides.add(); s.background.fill=C.white;
  title(s,1,"Current evidence and the design direction for this thesis","Published results show strong interpolation within curated datasets, while generalization and physical accountability remain the main unresolved problems.");

  // Three-stage landscape
  const xs=[62,427,792], ws=310;
  const heads=["Mechanistic models","Data-driven models","Physics–ML hybrids"];
  const nums=["01","02","03"];
  const fills=[C.pale,"#F1F0FA",C.cyan];
  const accents=[C.blue,"#7257A8",C.teal];
  const bodies=[
    "Typical form\nDSPM-DE and solution-diffusion equations model size, charge and partition effects.\n\nRequired inputs\nPore size, membrane charge, solute radius, pH, ionic strength and pressure.\n\nPractical limit\nUncertain parameters and idealized assumptions reduce accuracy across membranes and water matrices.",
    "Published evidence\nNF-10K: 9,921 literature records used with a molecular graph model.\nPFAS study: 2,353 records from 60 studies; test C-index 0.89 for medium-to-high rejection.\n\nPractical limit\nResults mainly support interpolation inside the represented chemistry and operating range.",
    "Evidence-based direction\nA 2026 review of 100 NF–ML studies identifies scarce heterogeneous data and limited external validation as persistent weaknesses.\n\nDesign implication\nLearning should modify traceable physical parameters, weaken outside the fitted domain and face independent external testing."
  ];
  for(let i=0;i<3;i++){
    rect(s,xs[i],152,310,354,fills[i],14,"#D4E0EA");
    rect(s,xs[i],152,310,8,accents[i],4,accents[i]);
    txt(s,nums[i],xs[i]+20,174,42,28,14,accents[i],true);
    txt(s,heads[i],xs[i]+20,204,270,42,22,C.navy,true);
    txt(s,bodies[i],xs[i]+20,250,270,238,16,C.ink,false);
  }
  // connectors and gap
  txt(s,"+",382,294,34,34,25,C.muted,true,"center");
  txt(s,"=",747,294,34,34,25,C.muted,true,"center");
  rect(s,62,530,1040,120,"#FFF8E8",10,"#EAC66B");
  txt(s,"Research gap and limitations",82,547,170,46,17,"#9A6812",true);
  txt(s,"Existing studies report strong performance within curated datasets, but few combine physical traceability, automatic handling of missing inputs and independent external validation. Heterogeneous reporting and sparse low-rejection cases limit reliable automation for new contaminants, membranes and water matrices.",262,542,815,76,17,C.ink,false);
  rect(s,1122,530,100,120,C.navy,10,C.navy);
  txt(s,"OPEN\nGAP",1135,558,74,54,15,C.white,true,"center");
  footer(s,"Sources: Dykstra et al., Water Research (2022); Ignácz et al., Nature Energy (2024); Abuhabib et al., Water Science & Technology (2026); Tomsovic et al., ES&T (2026).");
  s.speakerNotes.textFrame.setText(`Slide 1 speaker notes\n\nThis slide provides the evidence that determines the thesis architecture. Mechanistic models such as DSPM-DE and solution-diffusion describe identifiable transport mechanisms. They require membrane, solute and solution parameters that many literature datasets omit or estimate, which weakens transfer across experimental systems.\n\nData-driven studies demonstrate that useful prediction is possible when datasets are sufficiently large. Ignácz et al. curated 9,921 NF rejection records and trained a directed message-passing graph neural network using molecular and process inputs. Tomsovic et al. compiled 2,353 PFAS measurements from 60 studies and reported a test C-index of 0.89 for an XGBoost accelerated-failure-time model focused on medium-to-high rejection. The authors state that the model provides reliable interpolation within its established feature space.\n\nThese results do not remove the generalization problem. Abuhabib et al. reviewed 100 NF–ML publications and identified data scarcity, heterogeneous reporting and limited external validation as major challenges. Their review points to hybrid mechanistic–ML frameworks as a way to combine prediction with transparent physical interpretation.\n\nThese findings lead to four requirements for this thesis. First, the physical equation graph must remain the final prediction pathway. Second, ML may alter only bounded, named physical parameters. Third, confidence gates must reduce learned modification when inputs are incomplete or outside the fitted domain. Fourth, validation must include molecule-disjoint testing, an untouched external PFAS dataset and error analysis across rejection regimes.\n\nReferences:\nDykstra et al. (2022), Water Research 225, 119130. https://doi.org/10.1016/j.watres.2022.119130\nIgnácz et al. (2024), Nature Energy. https://doi.org/10.1038/s41560-024-01668-7\nAbuhabib et al. (2026), Water Science & Technology 93(6), 817–848. https://doi.org/10.2166/wst.2026.234\nTomsovic et al. (2026), Environmental Science & Technology 60(18), 13711–13723. https://doi.org/10.1021/acs.est.6c02287`);
}

// Slide 2
{
  const s=deck.slides.add(); s.background.fill=C.white;
  title(s,2,"Project scope: automated removal-rate prediction","One workflow accepts the available contaminant, membrane and operating inputs, completes the required calculations and returns the predicted removal rate.");

  // Left boundary statement
  txt(s,"Research objective",62,150,275,30,17,C.teal,true);
  txt(s,"Automate the complete process of predicting contaminant removal rate for NF and RO membranes, from user input to the final percentage result.",62,184,286,112,21,C.navy,true);
  line(s,367,152,367,647,C.line,1);

  // Central pipeline
  txt(s,"System developed",400,150,470,30,17,C.teal,true);
  const stages=[
    ["1","Collect available inputs","User selects a contaminant, membrane and any known operating conditions"],
    ["2","Complete missing parameters","The system retrieves or estimates the molecular and membrane properties required for calculation"],
    ["3","Run the prediction engine","Physics equations and the trained model evaluate the contaminant–membrane combination"],
    ["4","Return the removal rate","The application reports the predicted removal percentage with confidence and mechanism details"]
  ];
  let y=190;
  for(let i=0;i<stages.length;i++){
    rect(s,400,y,42,42,i===3?C.teal:C.navy,21,i===3?C.teal:C.navy);
    txt(s,stages[i][0],400,y,42,42,17,C.white,true,"center");
    txt(s,stages[i][1],458,y-2,185,28,19,C.navy,true);
    txt(s,stages[i][2],458,y+27,390,45,15,C.ink,false);
    if(i<3) line(s,421,y+44,421,y+76,C.line,2);
    y+=102;
  }

  // Right: included/excluded and evidence
  line(s,884,152,884,647,C.line,1);
  txt(s,"Automation boundary",918,150,300,30,17,C.teal,true);
  txt(s,"The workflow automates",918,192,220,25,17,C.green,true);
  txt(s,"• Input validation and unit handling\n• Chemical descriptor generation\n• Missing-parameter resolution\n• Removal-rate calculation and reporting",918,222,295,112,16,C.ink,false);
  txt(s,"The current version excludes",918,348,250,25,17,C.red,true);
  txt(s,"• Membrane design and manufacturing\n• Fouling and membrane ageing over time\n• Treatment cost and plant optimization\n• Guaranteed accuracy for every water matrix",918,378,295,112,16,C.ink,false);
  rect(s,918,510,295,132,C.pale,10,"#CAD9E5");
  txt(s,"Evidence completed",938,524,250,24,16,C.blue,true);
  txt(s,"Internal molecule-disjoint holdout: 369 rows\nCoupled V3: MAE 12.29, bias −0.15, R² 0.491\nExternal PFAS benchmark: 2,170 uncensored rows\nCurrent status: useful with stated limitations",938,554,252,72,14,C.ink,false);
  footer(s,"Project evidence: Coupled Physics–ML Hybrid V3 and External Dataset Validation, workspace records dated 2026.");
  s.speakerNotes.textFrame.setText(`Slide 2 speaker notes\n\nThe main target of this project is process automation. A user should not need to search several databases, calculate chemical descriptors, infer unavailable membrane properties, prepare a model-ready row and run separate equations manually. The application combines those steps into one removal-rate prediction workflow.\n\nThe process begins with whatever information the user has. The preferred case includes a contaminant and membrane, with pressure, pH, concentration and time supplied when available. The system validates the inputs and converts them into the internal units expected by the prediction engine.\n\nNext, the workflow generates molecular descriptors from the contaminant structure and resolves missing membrane or operating parameters using measured records, deterministic calculations or bounded inference. It then executes the physical mechanisms and the trained model automatically. The user receives the predicted removal rate as a percentage, supported by confidence and mechanism diagnostics.\n\nPhysical traceability, bounded learning and uncertainty handling support this automation goal. They improve the reliability and explainability of the result, but they are not the primary project target.\n\nCompleted internal testing used a molecule-disjoint holdout of 369 rows. Coupled V3 achieved MAE 12.29 rejection points, bias −0.15 and R² 0.491. External PFAS evaluation included 2,170 uncensored NF/RO rows. These results evaluate the automated predictor while also identifying cases where the system should present caution.\n\nInternal sources:\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md\nF:/heatdraft local/docs/External_Dataset_Validation.md`);
}

// Slide 3
{
  const s=deck.slides.add(); s.background.fill=C.white;
  title(s,3,"Sequential gating and physics–ML coupling","The model applies condition gates before transport, combines independent passage paths, then permits bounded parameter changes before the final equation rerun.");
  const rows=[
    {n:"01",h:"Mechanism gate",d:"Applicability × input confidence × domain confidence",img:"gate",y:150,fill:C.pale},
    {n:"02",h:"Sequential pore state",d:"Scale → pressure compaction → gated plasticization",img:"pore",y:260,fill:"#F7F5FB"},
    {n:"03",h:"Independent passage paths",d:"Pore, solution-diffusion, hydrophobic and defect transport remain separate",img:"parallel",y:370,fill:C.pale},
    {n:"04",h:"Coupled parameter update",d:"Confidence limits 13 named parameter modifiers; the complete physics graph runs again",img:"couple",y:480,fill:"#E7F6F3"}
  ];
  for(const r of rows){
    rect(s,62,r.y,1158,92,r.fill,8,"#D3E0E8");
    txt(s,r.n,82,r.y+17,44,22,14,C.teal,true);
    txt(s,r.h,138,r.y+11,250,28,19,C.navy,true);
    txt(s,r.d,138,r.y+43,282,36,14,C.muted,false);
    equation(s,r.img,440,r.y+14,748,58,`${r.h} equation`);
  }
  rect(s,440,588,748,58,"#F0FAF7",8,"#B8DDD2");
  equation(s,"final",475,599,678,34,"Final removal rate equation");
  txt(s,"FINAL OUTPUT",82,600,310,28,17,C.green,true);
  footer(s,"Equation sources: Independent Condition-Gated Hybrid Membrane Simulator and Coupled Physics–ML Hybrid V3.");
  s.speakerNotes.textFrame.setText(`Slide 3 speaker notes\n\nThe first equation defines the mechanism gate. Physical applicability, input confidence and equation-domain confidence are evaluated separately. Their product scales each raw mechanism value.\n\nThe pore state changes sequentially. The engine scales the raw pore radius, applies pressure compaction and then permits plasticization only through its own gate. All later size calculations use the final effective pore radius.\n\nThe pore, solution-diffusion, hydrophobic and defect passage pathways are evaluated independently and combined once. This prevents strong steric exclusion from deleting a physically possible parallel passage route.\n\nThe current coupled V3 model lets machine learning modify 13 named equation parameters. The coupling gate combines domain confidence, input completeness, mechanism clash and structural state. Every parameter remains inside its physical bound. The complete equation graph then runs again. The only final output is the removal rate generated by that rerun.\n\nInternal sources:\nF:/heatdraft local/docs/Independent_Gated_Hybrid_Simulator.md\nF:/heatdraft local/docs/Coupled_Physics_Hybrid_V3.md`);
}

// Slide 4
{
  const s=deck.slides.add(); s.background.fill=C.white;
  title(s,4,"Sequential equations in the physics calculation","The physics engine converts molecular and membrane properties into partition, transport, real rejection and the reported module-scale removal rate.");
  const rows=[
    {n:"01",h:"Hydrated size and diffusivity",d:"Molecular size, hydrogen bonding, temperature and viscosity",img:"molecular",y:150},
    {n:"02",h:"Combined partition and reflection",d:"Orientational steric × dielectric × Donnan exclusion",img:"partition",y:248},
    {n:"03",h:"Solute transport and polarization",d:"Hindered pore diffusion + dense-layer solution diffusion",img:"transport",y:346},
    {n:"04",h:"Spiegler–Kedem–Katchalsky rejection",d:"Water flux competes with solute permeability",img:"skk",y:444},
    {n:"05",h:"Observed and module-scale removal",d:"Correct for concentration polarization and cup-mixed permeate",img:"observed",y:542}
  ];
  line(s,91,173,91,584,C.teal,3);
  for(let i=0;i<rows.length;i++){
    const r=rows[i];
    rect(s,72,r.y+13,38,38,i===4?C.teal:C.navy,19,i===4?C.teal:C.navy);
    txt(s,String(i+1),72,r.y+13,38,38,15,C.white,true,"center");
    txt(s,r.h,132,r.y+4,310,28,18,C.navy,true);
    txt(s,r.d,132,r.y+35,310,34,14,C.muted,false);
    rect(s,470,r.y,750,74,i===4?"#E7F6F3":(i%2===0?C.pale:"#F7F5FB"),7,"#D3E0E8");
    equation(s,r.img,492,r.y+12,706,50,`${r.h} equation`);
  }
  footer(s,"Equation source: Calibrated RO/NF Engine, complete implemented equation sheet. Parallel bypass terms are described in the speaker notes.");
  s.speakerNotes.textFrame.setText(`Slide 4 speaker notes\n\nThe physics calculation follows five sequential stages.\n\nFirst, the engine enlarges the molecular radius to represent bound water and calculates aqueous diffusivity with the Stokes–Einstein relation.\n\nSecond, it combines orientational steric partition, dielectric exclusion and Donnan exclusion. The reflection coefficient follows from this total partition and convective hindrance.\n\nThird, total solute permeability combines hindered pore diffusion and solution diffusion through the dense polymer layer. The water-flux loop simultaneously calculates concentration polarization as CP = exp(Jw/k).\n\nFourth, the Spiegler–Kedem–Katchalsky equation converts reflection, water flux and solute permeability into real membrane rejection.\n\nFifth, the model corrects real rejection for concentration polarization. It evaluates hydrophobic bypass after SKK and then marches the local result through a ten-node module balance. The cup-mixed permeate concentration produces the final reported removal percentage, 100(1 − Cp/Cf). Defect leakage and the hydrophobic path remain parallel contributions so the pore equation cannot erase them.\n\nInternal source:\nF:/heatdraft local/docs/Engine_Equations_Calibrated.md`);
}

const stagingDir=path.join(workspaceDir,".codex-finalizer");
await fs.mkdir(stagingDir,{recursive:true});
await fs.mkdir(path.dirname(FINAL_PPTX),{recursive:true});
const candidatePath=path.join(stagingDir,"landscape_automation_gated_equations_v8_candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidatePath);
for(let i=0;i<deck.slides.items.length;i++){
  const slide=deck.slides.items[i];
  const png=await deck.export({slide,format:"png",scale:1});
  await fs.writeFile(path.join(TMP_DIR,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
await finalizePresentation({
  explicitTotalSlideCount:4,
  requiredNativeTableOwnerSlides:[],
  requiredNativeChartOwnerSlides:[],
  workspaceDir,
  candidatePath,
  finalPath:FINAL_PPTX,
  pythonExecutable:RUNTIME_PYTHON,
  integrityValidatorPath:path.join(SKILL_DIR,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(SKILL_DIR,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit"],
  fontPolicy:{basis:"design",families:[font]},
  verifyArtifactToolImport:true,
  receiptPath:path.join(stagingDir,"landscape_automation_gated_equations_v8.validation.json")
});
console.log(FINAL_PPTX);
