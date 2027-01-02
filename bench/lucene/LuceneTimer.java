// Times Lucene's BM25 top-k, one query at a time, for bench/lucene_ab.py.
//
// java -cp anserini-fatjar.jar:. LuceneTimer INDEX K1 B
// java -cp anserini-fatjar.jar:. LuceneTimer merge INDEX   (forceMerge(1), timed)
// java -cp anserini-fatjar.jar:. LuceneTimer analyze       (stdin lines -> tokens joined by U+0001)
//
// Reads requests on stdin, one per line, and answers each on one stdout line:
//   "q <k> <query text>"  ->  "<ns> <cpu_ns> <id>:<score bits hex> ..."
//   "exit"                ->  ends
// The timed span is what our engine's profile_batch times: the query text
// analysed with Anserini's default English analyzer (Porter, Lucene's 33
// stop words), Anserini's bag-of-words query built, and Lucene's own
// IndexSearcher.search(query, k): its default top-k collector with block-max
// pruning once 1,000 hits are counted, on the calling thread (no executor).
// Turning the hits into collection ids reads a stored field, after the
// timer stops, as our engine's id lookup does. Scores are written as their
// float bits, so the driver compares them exactly.

import io.anserini.analysis.DefaultEnglishAnalyzer;
import io.anserini.index.Constants;
import io.anserini.search.query.BagOfWordsQueryGenerator;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadMXBean;
import java.nio.charset.StandardCharsets;
import java.nio.file.Paths;
import java.util.Set;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.codecs.Codec;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.SegmentInfos;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;

public final class LuceneTimer {
  // One segment, as Anserini's -optimize leaves it, written with the codec the
  // index was built with; prints "merged <ms> segments <before> <after>".
  static void merge(String path) throws Exception {
    FSDirectory dir = FSDirectory.open(Paths.get(path));
    SegmentInfos infos = SegmentInfos.readLatestCommit(dir);
    Codec codec = infos.info(0).info.getCodec();
    int before = infos.size();
    long t0 = System.nanoTime();
    IndexWriterConfig config = new IndexWriterConfig().setCodec(codec);
    try (IndexWriter writer = new IndexWriter(dir, config)) {
      writer.forceMerge(1);
      writer.commit();
    }
    long ms = (System.nanoTime() - t0) / 1_000_000;
    int after = SegmentInfos.readLatestCommit(dir).size();
    System.out.println("merged " + ms + " segments " + before + " " + after + " codec " + codec.getName());
  }

  // Each stdin line analysed by the analyzer the index and queries use; one
  // output line per input line, its tokens joined by U+0001.
  static void analyze() throws Exception {
    org.apache.lucene.analysis.Analyzer an = DefaultEnglishAnalyzer.newDefaultInstance();
    BufferedReader in =
        new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8), 1 << 16);
    BufferedWriter out =
        new BufferedWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8), 1 << 16);
    String line;
    while ((line = in.readLine()) != null) {
      StringBuilder sb = new StringBuilder();
      try (org.apache.lucene.analysis.TokenStream ts = an.tokenStream(Constants.CONTENTS, line)) {
        org.apache.lucene.analysis.tokenattributes.CharTermAttribute term =
            ts.addAttribute(org.apache.lucene.analysis.tokenattributes.CharTermAttribute.class);
        ts.reset();
        boolean first = true;
        while (ts.incrementToken()) {
          if (!first) sb.append('\u0001');
          sb.append(term);
          first = false;
        }
        ts.end();
      }
      out.write(sb.toString());
      out.write('\n');
    }
    out.flush();
  }

  // The collection statistics BM25Similarity scores with, and its avgdl as
  // avgFieldLength computes it (float bits in hex).
  static void stats(String index) throws Exception {
    try (DirectoryReader r = DirectoryReader.open(FSDirectory.open(Paths.get(index)))) {
      org.apache.lucene.search.CollectionStatistics cs =
          new IndexSearcher(r).collectionStatistics(Constants.CONTENTS);
      float avg = (float) (cs.sumTotalTermFreq() / (double) cs.docCount());
      System.out.println("stats " + cs.maxDoc() + " " + cs.docCount() + " " + cs.sumTotalTermFreq()
          + " " + Integer.toHexString(Float.floatToIntBits(avg)));
    }
  }

  public static void main(String[] args) throws Exception {
    if (args[0].equals("stats")) {
      stats(args[1]);
      return;
    }
    if (args[0].equals("analyze")) {
      analyze();
      return;
    }
    if (args[0].equals("merge")) {
      merge(args[1]);
      return;
    }
    DirectoryReader reader = DirectoryReader.open(FSDirectory.open(Paths.get(args[0])));
    IndexSearcher searcher = new IndexSearcher(reader);
    searcher.setSimilarity(new BM25Similarity(Float.parseFloat(args[1]), Float.parseFloat(args[2])));
    Analyzer analyzer = DefaultEnglishAnalyzer.newDefaultInstance();
    BagOfWordsQueryGenerator generator = new BagOfWordsQueryGenerator();
    StoredFields stored = reader.storedFields();
    Set<String> idField = Set.of(Constants.ID);
    ThreadMXBean mx = ManagementFactory.getThreadMXBean();
    BufferedReader in =
        new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    BufferedWriter out =
        new BufferedWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8), 1 << 16);
    out.write("ready " + reader.numDocs() + " segments " + reader.leaves().size() + "\n");
    out.flush();
    String line;
    StringBuilder sb = new StringBuilder();
    while ((line = in.readLine()) != null) {
      if (line.equals("exit")) {
        break;
      }
      int a = line.indexOf(' ');
      int b = line.indexOf(' ', a + 1);
      int k = Integer.parseInt(line.substring(a + 1, b));
      String text = line.substring(b + 1);
      long cpu0 = mx.getCurrentThreadCpuTime();
      long t0 = System.nanoTime();
      Query query = generator.buildQuery(Constants.CONTENTS, analyzer, text);
      TopDocs top = searcher.search(query, k);
      long ns = System.nanoTime() - t0;
      long cpu = mx.getCurrentThreadCpuTime() - cpu0;
      sb.setLength(0);
      sb.append(ns).append(' ').append(cpu);
      for (ScoreDoc d : top.scoreDocs) {
        String id = stored.document(d.doc, idField).get(Constants.ID);
        sb.append(' ').append(id).append(':').append(Integer.toHexString(Float.floatToIntBits(d.score)));
      }
      out.write(sb.append('\n').toString());
      out.flush();
    }
  }
}
