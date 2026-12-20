import { describe, expect, it } from 'vitest';
import { parseResult } from './api';

describe('parseResult', () => {
  it('accepts typed route metadata and traceable citations', () => {
    expect(parseResult({answer:'Policy answer',route:'rag',refusal:false,tools:[],citations:[{title:'Leave',section:'Notice',source_path:'leave-and-attendance.md'}]}).citations[0].source_path).toBe('leave-and-attendance.md');
  });
  it('rejects malformed API payloads and citations', () => {
    expect(() => parseResult({answer:3,route:'rag',refusal:false,tools:[],citations:[]})).toThrow(/invalid response/);
    expect(() => parseResult({answer:'x',route:'rag',refusal:false,tools:[],citations:[{title:'x',section:4}]})).toThrow(/malformed/);
    expect(() => parseResult(null)).toThrow(/invalid response/);
  });
});
