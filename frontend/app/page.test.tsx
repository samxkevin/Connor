import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import Home from './page';
import { requestConnor } from '../lib/api';
vi.mock('../lib/api', async importOriginal => ({...(await importOriginal<typeof import('../lib/api')>()), requestConnor:vi.fn()}));
const mockedRequest = vi.mocked(requestConnor);

describe('CONNOR demo screen', () => {
  beforeEach(() => mockedRequest.mockReset());
  it('submits an example question and renders a traceable RAG citation', async () => {
    mockedRequest.mockResolvedValue({answer:'Request leave five days ahead.',route:'rag',refusal:false,tools:[],citations:[{title:'Leave and Attendance',section:'Annual leave',source_path:'leave-and-attendance.md'}]});
    render(<Home/>); fireEvent.click(screen.getByRole('button',{name:/How do I request annual leave/}));
    await screen.findByText('Request leave five days ahead.');
    expect(screen.getByText(/leave-and-attendance\.md/)).toBeInTheDocument();
    expect(mockedRequest).toHaveBeenCalledWith('/api/ask',expect.objectContaining({method:'POST'}));
  });
  it('shows refusals and useful network failures', async () => {
    mockedRequest.mockResolvedValueOnce({answer:'I cannot verify that.',route:'rag',refusal:true,tools:[],citations:[]});
    render(<Home/>); fireEvent.change(screen.getByLabelText('Your question'),{target:{value:'What policy applies?'}}); fireEvent.click(screen.getByRole('button',{name:'Ask Connor →'}));
    await screen.findByText('I cannot verify that.');
    mockedRequest.mockRejectedValueOnce(new Error('Helpdesk temporarily unavailable'));
    fireEvent.change(screen.getByLabelText('Your question'),{target:{value:'Another question'}}); fireEvent.click(screen.getByRole('button',{name:'Ask Connor →'}));
    await waitFor(()=>expect(screen.getByRole('alert')).toHaveTextContent('Helpdesk temporarily unavailable'));
  });
});
