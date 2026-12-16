import fs from 'fs';
import type { NextApiRequest, NextApiResponse } from 'next';
import path from 'path';
import { DATA_ROOT } from '../../lib/csv';
import { DOWNLOADS } from '../../lib/downloads';

/** GET /api/download?file=host_outlook.csv */
export default function handler(req: NextApiRequest, res: NextApiResponse) {
  const name = String(req.query.file ?? '');
  const entry = DOWNLOADS[name];
  if (!entry) return res.status(404).json({ error: 'Unknown file', available: Object.keys(DOWNLOADS) });
  const full = path.join(DATA_ROOT, entry.file);
  if (!fs.existsSync(full)) return res.status(404).json({ error: `${name} has not been generated yet` });
  res.setHeader('Content-Type', name.endsWith('.json') ? 'application/json' : 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="nodes-and-nations_${name}"`);
  fs.createReadStream(full).pipe(res);
}
