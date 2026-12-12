/**
 * 도마교 도로 파손 판정기 — 구글 앱스크립트 웹앱
 * index.html(모델 가중치와 예시 사진이 들어 있는 한 장짜리 페이지)을 보여 주고,
 * 사진을 판정할 때마다 결과를 구글 시트에 한 줄씩 기록한다.
 */

// 웹앱 주소로 들어오면 index.html을 보여 준다
function doGet() {
  return HtmlService.createHtmlOutputFromFile('index')
    .setTitle('도마교 도로 파손 판정기')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

// 기록용 시트를 찾는다. 처음 한 번은 새로 만들고, 그 주소를 스크립트 속성에 저장한다
function getSheet_() {
  const props = PropertiesService.getScriptProperties();
  const id = props.getProperty('SHEET_ID');
  if (id) return SpreadsheetApp.openById(id).getSheets()[0];
  const ss = SpreadsheetApp.create('도마교 도로 파손 판정 기록');
  props.setProperty('SHEET_ID', ss.getId());
  const sh = ss.getSheets()[0];
  sh.appendRow(['판정 시각', '사진', '판정한 칸', '균열 의심 칸', '포트홀 의심 칸', '기준값 t', '가장 높은 파손 확률']);
  return sh;
}

// 페이지(index.html)가 google.script.run.logResult(...)로 부르는 함수
function logResult(r) {
  getSheet_().appendRow([new Date(), r.name, r.n, r.crack, r.pothole, r.t, r.maxp]);
  return true;
}
