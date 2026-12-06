#!/usr/bin/env python3
"""Writes the defense deck as a .pptx with the standard library only: one full-bleed 1920x1080 render per slide,
a transparent click area over every thesis link, and the speaker notes (Hebrew paragraphs right-to-left, then the
English section) in PowerPoint's notes pane. Usage: build_pptx.py RH_DIR OUT.pptx [SLIDES.json]"""
import json, os, sys, zipfile, struct, zlib
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
RH, OUT = sys.argv[1], sys.argv[2]
S = json.load(open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'slides.json'), encoding='utf-8'))   # optional 3rd arg: another notes file
LINKS = json.load(open(os.path.join(RH, 'links.json'), encoding='utf-8'))

NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
CX, CY = 12192000, 6858000          # 13.333 in x 7.5 in
K = CX / 1920                       # EMU per rendered pixel
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def attr(s):
    return escape(s, {'"': '&quot;'})


def rels(items):
    body = ''.join(f'<Relationship Id="{i}" Type="{R}/{t}" Target="{attr(g)}"' + (' TargetMode="External"' if ext else '') + '/>'
                   for i, t, g, ext in items)
    return XML + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


def clear_png():
    raw = b'\x00' + b'\x00\x00\x00\x00' * 4
    data = b''.join(raw for _ in range(4))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 4, 4, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(data)) + chunk(b'IEND', b'')


THEME = XML + f'''<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Defense"><a:themeElements>
<a:clrScheme name="Defense"><a:dk1><a:srgbClr val="0F1C2B"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="3A4856"/></a:dk2><a:lt2><a:srgbClr val="F4F6F8"/></a:lt2>
<a:accent1><a:srgbClr val="1D5AA6"/></a:accent1><a:accent2><a:srgbClr val="BE5A1E"/></a:accent2><a:accent3><a:srgbClr val="2B6B3D"/></a:accent3><a:accent4><a:srgbClr val="7A5200"/></a:accent4><a:accent5><a:srgbClr val="962D2D"/></a:accent5><a:accent6><a:srgbClr val="5B8FCC"/></a:accent6>
<a:hlink><a:srgbClr val="1D5AA6"/></a:hlink><a:folHlink><a:srgbClr val="5B8FCC"/></a:folHlink></a:clrScheme>
<a:fontScheme name="Defense"><a:majorFont><a:latin typeface="Cambria"/><a:ea typeface=""/><a:cs typeface="Arial"/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface="Arial"/></a:minorFont></a:fontScheme>
<a:fmtScheme name="Defense"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
<a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>
</a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'''

GRP = '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
CLRMAP = '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'

MASTER = XML + f'<p:sldMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{GRP}</p:spTree></p:cSld>{CLRMAP}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
LAYOUT = XML + f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Full-bleed render"><p:spTree>{GRP}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'


def ph_sp(i, name, ph, x, y, w, h, extra=''):
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{name}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr>{ph}</p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>{extra}</p:sp>')


NOTES_MASTER = XML + (f'<p:notesMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{GRP}'
    + ph_sp(2, 'Slide Image Placeholder 1', '<p:ph type="sldImg" idx="2"/>', 1371600, 365760, 4114800, 2314575)
    + ph_sp(3, 'Notes Placeholder 2', '<p:ph type="body" sz="quarter" idx="3"/>', 457200, 2834640, 5943600, 6035040,
            '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody>')
    + f'</p:spTree></p:cSld>{CLRMAP}<p:notesStyle><a:lvl1pPr marL="0" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1">'
      '<a:defRPr sz="1150" kern="1200"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr></a:lvl1pPr></p:notesStyle></p:notesMaster>')


def is_he(t):
    return any('֐' <= c <= '׿' for c in t)


CS_AR = '<a:cs typeface="Arial"/>'


def runs(t, lang, cs):
    """The author's notes use markdown-style **bold**: each ** toggles bold, the markers themselves are dropped."""
    out, bold = [], False
    for k, part in enumerate(t.split('**')):
        if k:
            bold = not bold
        if part:
            b = ' b="1"' if bold else ''
            alt = ' altLang="en-US"' if lang == 'he-IL' else ''
            out.append(f'<a:r><a:rPr lang="{lang}"{alt} sz="1150"{b} dirty="0">{cs}</a:rPr><a:t>{escape(part)}</a:t></a:r>')
    return ''.join(out)


def para(t):
    heading = t.lstrip().startswith('#')
    if heading:                       # "### **Title**" -> a bold title line
        t = t.lstrip().lstrip('#').strip()
        if '**' not in t:
            t = f'**{t}**'
    elif t.startswith('- '):          # "- item" -> a bullet character
        t = '• ' + t[2:]
    if is_he(t):
        return f'<a:p><a:pPr algn="r" rtl="1"/>{runs(t, "he-IL", CS_AR)}</a:p>'
    if not t:
        return '<a:p><a:pPr algn="l" rtl="0"/><a:endParaRPr lang="en-US" sz="1150" dirty="0"/></a:p>'
    return f'<a:p><a:pPr algn="l" rtl="0"/>{runs(t, "en-US", "")}</a:p>'


def notes_xml(lines):
    body = ''.join(para(l) for l in lines)
    return XML + (f'<p:notes {NS}><p:cSld><p:spTree>{GRP}'
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="1371600" y="365760"/><a:ext cx="4114800" cy="2314575"/></a:xfrm></p:spPr></p:sp>'
        '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="457200" y="2834640"/><a:ext cx="5943600" cy="6035040"/></a:xfrm></p:spPr>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/>{body}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')


def pic(i, name, descr, rid, x, y, w, h, link=None):
    hl = f'<a:hlinkClick r:id="{link[0]}" tooltip="{attr(link[1])}"/>' if link else ''
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="{attr(name)}" descr="{attr(descr)}">{hl}</p:cNvPr><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


z = zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED)
n = len(S)
ct = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
      '<Default Extension="xml" ContentType="application/xml"/>', '<Default Extension="png" ContentType="image/png"/>',
      '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
      '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
      '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
      '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
      '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
      '<Override PartName="/ppt/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
      '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
      '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
      '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
      '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
      '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>']
links_total = 0
sections, cur = [], None
for k, s in enumerate(S, 1):
    if s['section']:
        cur = [s['section'], []]; sections.append(cur)
    cur[1].append(255 + k)
    z.write(os.path.join(RH, 'png', s['id'] + '.png'), f'ppt/media/slide{k}.png')
    rl = [('rId1', 'slideLayout', '../slideLayouts/slideLayout1.xml', False), ('rId2', 'image', f'../media/slide{k}.png', False),
          ('rId3', 'notesSlide', f'../notesSlides/notesSlide{k}.xml', False), ('rId4', 'image', '../media/clear.png', False)]
    shapes = [pic(2, 'Slide render', s['title'], 'rId2', 0, 0, CX, CY)]
    for j, r in enumerate(LINKS.get(s['id'], []), 1):
        pad = 3
        rid = f'rIdL{j}'
        rl.append((rid, 'hyperlink', r['href'], True))
        x, y = round((r['x'] - pad) * K), round((r['y'] - pad) * K)
        w, h = round((r['w'] + 2 * pad) * K), round((r['h'] + 2 * pad) * K)
        label = r['text'].strip()
        shapes.append(pic(2 + j, f'Thesis link {j}', f'Link to the thesis PDF: {label}', 'rId4', x, y, w, h, (rid, f'Thesis PDF: {label}')))
        links_total += 1
    z.writestr(f'ppt/slides/slide{k}.xml', XML + f'<p:sld {NS}><p:cSld><p:spTree>{GRP}{"".join(shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')
    z.writestr(f'ppt/slides/_rels/slide{k}.xml.rels', rels(rl))
    z.writestr(f'ppt/notesSlides/notesSlide{k}.xml', notes_xml(s['lines'] if 'lines' in s else s['he'] + ['', 'ENGLISH:'] + s['en']))
    z.writestr(f'ppt/notesSlides/_rels/notesSlide{k}.xml.rels', rels([('rId1', 'notesMaster', '../notesMasters/notesMaster1.xml', False), ('rId2', 'slide', f'../slides/slide{k}.xml', False)]))
    ct.append(f'<Override PartName="/ppt/slides/slide{k}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>')
    ct.append(f'<Override PartName="/ppt/notesSlides/notesSlide{k}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>')
z.writestr('ppt/media/clear.png', clear_png())

sec_xml = ''.join(f'<p14:section name="{attr(nm)}" id="{{8F1C{i:04d}-1D5A-4A66-BE5A-1E0F1C2B{i:04d}}}"><p14:sldIdLst>' + ''.join(f'<p14:sldId id="{sid}"/>' for sid in ids) + '</p14:sldIdLst></p14:section>'
                  for i, (nm, ids) in enumerate(sections, 1))
pres_rels = [('rId1', 'slideMaster', 'slideMasters/slideMaster1.xml', False), ('rId2', 'notesMaster', 'notesMasters/notesMaster1.xml', False),
             ('rId3', 'theme', 'theme/theme1.xml', False), ('rId4', 'presProps', 'presProps.xml', False), ('rId5', 'viewProps', 'viewProps.xml', False),
             ('rId6', 'tableStyles', 'tableStyles.xml', False)] + [(f'rId{10 + k}', 'slide', f'slides/slide{k}.xml', False) for k in range(1, n + 1)]
z.writestr('ppt/presentation.xml', XML + f'<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
           '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'
           + ''.join(f'<p:sldId id="{255 + k}" r:id="rId{10 + k}"/>' for k in range(1, n + 1))
           + f'</p:sldIdLst><p:sldSz cx="{CX}" cy="{CY}"/><p:notesSz cx="6858000" cy="9144000"/>'
           '<p:extLst><p:ext uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}"><p14:sectionLst xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main">'
           + sec_xml + '</p14:sectionLst></p:ext></p:extLst></p:presentation>')
z.writestr('ppt/_rels/presentation.xml.rels', rels(pres_rels))
z.writestr('ppt/slideMasters/slideMaster1.xml', MASTER)
z.writestr('ppt/slideMasters/_rels/slideMaster1.xml.rels', rels([('rId1', 'slideLayout', '../slideLayouts/slideLayout1.xml', False), ('rId2', 'theme', '../theme/theme1.xml', False)]))
z.writestr('ppt/slideLayouts/slideLayout1.xml', LAYOUT)
z.writestr('ppt/slideLayouts/_rels/slideLayout1.xml.rels', rels([('rId1', 'slideMaster', '../slideMasters/slideMaster1.xml', False)]))
z.writestr('ppt/notesMasters/notesMaster1.xml', NOTES_MASTER)
z.writestr('ppt/notesMasters/_rels/notesMaster1.xml.rels', rels([('rId1', 'theme', '../theme/theme2.xml', False)]))
z.writestr('ppt/theme/theme1.xml', THEME)
z.writestr('ppt/theme/theme2.xml', THEME)
z.writestr('ppt/presProps.xml', XML + f'<p:presentationPr {NS}/>')
z.writestr('ppt/viewProps.xml', XML + f'<p:viewPr {NS}><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="60000"/></p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>')
z.writestr('ppt/tableStyles.xml', XML + '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>')
z.writestr('docProps/core.xml', XML + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
           '<dc:title>Deep Learning Architectures for Two-Hop Relay Communication: M.Sc. thesis defense</dc:title><dc:creator>Gil Zukerman</dc:creator>'
           '<dcterms:created xsi:type="dcterms:W3CDTF">2026-12-05T00:00:00Z</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-05T00:00:00Z</dcterms:modified></cp:coreProperties>')
z.writestr('docProps/app.xml', XML + f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office PowerPoint</Application><Slides>{n}</Slides><Notes>{n}</Notes></Properties>')
z.writestr('_rels/.rels', rels([('rId1', 'officeDocument', 'ppt/presentation.xml', False),
                                ('rId2', 'http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties'.replace(R + '/', ''), 'docProps/core.xml', False),
                                ('rId3', 'extended-properties', 'docProps/app.xml', False)]))
z.writestr('[Content_Types].xml', XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + ''.join(ct) + '</Types>')
z.close()
print('slides', n, 'links', links_total, 'sections', len(sections), 'bytes', os.path.getsize(OUT))
