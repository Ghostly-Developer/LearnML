#!/usr/bin/env node
'use strict';
// Checks that every local <script src> and <link rel="stylesheet" href> in
// index.html exists under the site root. File names are compared
// case-sensitively (directory listings are checked, not fs.existsSync, which is
// case-insensitive on Windows), so a reference that works on a Windows dev
// machine but would 404 on the Linux deploy servers also fails here.
//
// Usage: node tools/check-site.js [siteRoot]
//   siteRoot defaults to the current directory. Pass the collected folder
//   (for example _site or public) to check what will actually be published.
// Exit code 0 when everything resolves, 1 otherwise.

const fs = require('fs');
const path = require('path');

const root = path.resolve(process.argv[2] || '.');
const htmlPath = path.join(root, 'index.html');

// True only if relPath names an existing regular file, matching every path
// segment exactly (same case) against the directory listing.
function fileExistsExact(rootDir, relPath) {
  const parts = relPath.split('/').filter((p) => p !== '' && p !== '.');
  if (parts.length === 0 || parts.includes('..')) return false;
  let dir = rootDir;
  for (let i = 0; i < parts.length; i++) {
    let entries;
    try {
      entries = fs.readdirSync(dir);
    } catch (e) {
      return false;
    }
    if (!entries.includes(parts[i])) return false;
    dir = path.join(dir, parts[i]);
  }
  try {
    return fs.statSync(dir).isFile();
  } catch (e) {
    return false;
  }
}

if (!fs.existsSync(htmlPath)) {
  console.error('check-site: index.html not found in ' + root);
  process.exit(1);
}

// Drop comments so commented-out tags are not checked.
const html = fs.readFileSync(htmlPath, 'utf8').replace(/<!--[\s\S]*?-->/g, '');

const tagRe = /<(script|link)\b([^>]*)>/gi;
const attrRe = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/g;

const refs = [];
let tag;
while ((tag = tagRe.exec(html)) !== null) {
  const name = tag[1].toLowerCase();
  const attrs = {};
  let a;
  attrRe.lastIndex = 0;
  while ((a = attrRe.exec(tag[2])) !== null) {
    attrs[a[1].toLowerCase()] = a[2] !== undefined ? a[2] : a[3] !== undefined ? a[3] : a[4];
  }
  let ref = null;
  if (name === 'script' && attrs.src !== undefined) {
    ref = attrs.src;
  } else if (name === 'link' && attrs.href !== undefined) {
    const rel = (attrs.rel || '').toLowerCase().split(/\s+/);
    if (rel.includes('stylesheet')) ref = attrs.href;
  }
  if (ref === null) continue;

  ref = ref.trim();
  // Skip data: URIs and any absolute URL (http:, https:, //host, etc.).
  if (ref === '' || /^[a-z][a-z0-9+.-]*:/i.test(ref) || ref.startsWith('//')) continue;

  // Strip any ?query or #hash, then decode %XX escapes.
  let file = ref.split(/[?#]/)[0];
  try {
    file = decodeURIComponent(file);
  } catch (e) {
    // Leave undecodable names as written; they will simply not be found.
  }
  file = file.replace(/^\/+/, '');
  if (file === '') continue;

  refs.push({ tag: name, file, raw: ref });
}

const missing = refs.filter((r) => !fileExistsExact(root, r.file));

if (missing.length > 0) {
  for (const m of missing) {
    console.error('MISSING: ' + m.file + '  (referenced as <' + m.tag + '> "' + m.raw + '" in index.html)');
  }
  console.error('check-site: ' + missing.length + ' of ' + refs.length + ' local reference(s) missing under ' + root);
  process.exit(1);
}

console.log('check-site: OK, ' + refs.length + ' local reference(s) in index.html all exist under ' + root);
process.exit(0);
