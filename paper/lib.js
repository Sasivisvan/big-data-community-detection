// Shared docx helpers for the BD-34 paper and the Review-1 report.
const fs = require("fs");
const path = require("path");
const d = require("docx");

const FONT = "Times New Roman";
const A4 = { width: 11906, height: 16838 };
const MARGIN = 1080; // 0.75 in, as in the literature survey
const CONTENT_W = A4.width - 2 * MARGIN; // 9746 DXA

// ---- inline markup: **bold**, *italic*, `code`, ^sup^, ~sub~
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\^[^^]+\^|~[^~]+~)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new d.TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new d.TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("`")) out.push(new d.TextRun({ text: t.slice(1, -1), font: "Courier New", size: (base.size || 22) - 2 }));
    else if (t.startsWith("^")) out.push(new d.TextRun({ text: t.slice(1, -1), superScript: true, font: FONT, ...base }));
    else if (t.startsWith("~")) out.push(new d.TextRun({ text: t.slice(1, -1), subScript: true, font: FONT, ...base }));
    else out.push(new d.TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new d.TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

const P = (text, opts = {}) =>
  new d.Paragraph({
    alignment: opts.align || d.AlignmentType.JUSTIFIED,
    spacing: { after: opts.after ?? 120, before: opts.before ?? 0, line: 264 },
    indent: opts.indent,
    keepNext: opts.keepNext,
    children: runs(text, opts.run || {}),
  });

const H1 = (text) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, children: [new d.TextRun({ text, font: FONT })] });
const H2 = (text) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_2, children: [new d.TextRun({ text, font: FONT })] });

const bullets = (items, ref = "bullets") =>
  items.map((t) => new d.Paragraph({ numbering: { reference: ref, level: 0 }, alignment: d.AlignmentType.JUSTIFIED,
    spacing: { after: 60, line: 264 }, children: runs(t) }));

const numbered = (items) => bullets(items, "numbers");

const EQ = (text, num) =>
  new d.Paragraph({
    alignment: d.AlignmentType.CENTER,
    spacing: { before: 60, after: 100 },
    tabStops: [{ type: d.TabStopType.RIGHT, position: CONTENT_W }],
    children: [...runs(text, { italics: false }), ...(num ? [new d.TextRun({ text: `\t(${num})`, font: FONT })] : [])],
  });

const caption = (text) =>
  new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { before: 60, after: 160 }, keepNext: false,
    children: runs(text, { size: 18 }) });

const tableCaption = (text) =>
  new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
    children: runs(text, { size: 18 }) });

function figure(file, widthIn, text) {
  const buf = fs.readFileSync(file);
  // PNG size from IHDR
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = widthIn * 96;
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 40 },
      children: [new d.ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) },
        altText: { title: text.slice(0, 60), description: text, name: path.basename(file) } })] }),
    caption(text),
  ];
}

const border = { style: d.BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

// headers: [..], rows: [[..]], widths: DXA summing to CONTENT_W (or less); opts.shade: row indices to shade,
// opts.section: row indices that span all columns (category rows)
function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const size = opts.size || 18;
  const cell = (text, i, header, shade, span) =>
    new d.TableCell({
      width: { size: span ? total : widths[i], type: d.WidthType.DXA },
      columnSpan: span ? widths.length : undefined,
      borders,
      shading: header ? { fill: "BFBFBF", type: d.ShadingType.CLEAR, color: "auto" }
        : shade ? { fill: "E7E6E6", type: d.ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      verticalAlign: d.VerticalAlign.CENTER,
      children: String(text).split("\n").map((line) => new d.Paragraph({
        alignment: (opts.alignRight || []).includes(i) && !header ? d.AlignmentType.RIGHT : d.AlignmentType.LEFT,
        children: runs(line, { size, bold: header || span ? true : undefined }) })),
    });
  const trs = [new d.TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) })];
  rows.forEach((r, ri) => {
    if ((opts.section || []).includes(ri)) trs.push(new d.TableRow({ children: [cell(r[0], 0, false, true, true)] }));
    else trs.push(new d.TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, (opts.shade || []).includes(ri))) }));
  });
  return new d.Table({ width: { size: total, type: d.WidthType.DXA }, columnWidths: widths, rows: trs,
    alignment: d.AlignmentType.CENTER });
}

function documentFor(children, title) {
  return new d.Document({
    creator: "BD-34",
    title,
    styles: {
      default: { document: { run: { font: FONT, size: 22 } } },
      paragraphStyles: [
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 23, bold: true, italics: true }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
      ],
    },
    numbering: { config: [
      { reference: "bullets", levels: [{ level: 0, format: d.LevelFormat.BULLET, text: "\u2022", alignment: d.AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: d.LevelFormat.DECIMAL, text: "%1.", alignment: d.AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    ] },
    sections: [{
      properties: { page: { size: A4, margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN } } },
      footers: { default: new d.Footer({ children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER,
        children: [new d.TextRun({ children: [d.PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
      children,
    }],
  });
}

async function save(doc, file) {
  const buf = await d.Packer.toBuffer(doc);
  fs.writeFileSync(file, buf);
  return buf.length;
}

module.exports = { d, FONT, CONTENT_W, runs, P, H1, H2, bullets, numbered, EQ, caption, tableCaption, figure, table,
  documentFor, save };
