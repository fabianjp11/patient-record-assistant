import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';

export interface AskResponse {
  answer: string;
  tools_used: string[];
  thread_id: string;
}

@Injectable({ providedIn: 'root' })
export class ChatService {
  private readonly http = inject(HttpClient);
  private threadId: string | null = null;

  ask(question: string): Observable<AskResponse> {
    // Relative URL: in development, the proxy forwards it to the API.
    return this.http
      .post<AskResponse>('/ask', { question, thread_id: this.threadId })
      .pipe(tap((response) => (this.threadId = response.thread_id)));
  }

  newConversation(): void {
    this.threadId = null;
  }
}
